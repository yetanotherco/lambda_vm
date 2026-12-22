//! [`Blake3Chain`] hashes RV64 commitments as one BLAKE3 chunk of any length.
//! Split the message into 64-byte blocks and zero-pad the last. Start at [`BLAKE3_IV`]
//! with counter 0 throughout. Set `CHUNK_START` on the first block and
//! `CHUNK_END | ROOT` on the last, with its actual byte count as `block_len`.
//! The digest is the first eight output words in little-endian order.
//!
//! At seven rounds, messages of at most 1024 bytes agree with `blake3::hash`
//! because a single chunk's output is the root. Longer messages stay in the
//! same chain, so the framing diverges from standard BLAKE3.
//!
//! A 64-byte Merkle parent has `flags = 0x0B`, `block_len = 64`, `h = IV` and `t = 0`.
//! `hash_new_parent` and `math-cuda/kernels/blake3.cu` use that same compression,
//! so batched and pair leaves hash the same two digests identically.

use digest::{FixedOutput, FixedOutputReset, HashMarker, Output, OutputSizeUser, Reset, Update};

use super::{BLAKE3_IV, BLAKE3_ROUNDS, blake3_compress_rounds};

/// Bytes in one BLAKE3 message block.
pub const BLOCK_LEN: usize = 64;

/// This block begins the chunk. Set on the first block only.
const CHUNK_START: u32 = 1;
/// This block ends the chunk. Set on the last block only.
const CHUNK_END: u32 = 2;
/// This compression produces the root output. Set on the last block only —
/// a single-chunk message's chunk output *is* its root output.
const ROOT: u32 = 8;

/// The flags of a message that is one block long: first and last at once. Equal
/// to `CHUNK_START | CHUNK_END | ROOT`, and the framing every Merkle parent uses.
pub const FLAGS_ONE_BLOCK: u32 = CHUNK_START | CHUNK_END | ROOT;

// -------------------------------------------------------------------------
// The framing, in closed form
// -------------------------------------------------------------------------
//
// [`Blake3Chain`] below expresses the same schedule against its streaming state
// (`started`, `is_final`), which is the right shape for a hasher fed one byte at
// a time and the wrong shape for anything that knows the whole length up front.
// The Lambda VM's straight-line eDSL emitter is exactly that: shapes are
// compile-time, so it emits block `i` of `n` with the flags and `block_len`
// already decided.
//
// These three functions are hoisted so the emitter READS the schedule rather
// than restating it. A second statement of "which block carries CHUNK_START" is
// the single most likely way for an in-machine hash to differ from the host's by
// one compression's flags — a difference that produces a perfectly valid proof
// of the wrong digest. `the_streaming_chain_follows_the_closed_form_schedule`
// drives the streaming hasher against these and is what keeps them one
// definition rather than two that happen to agree.

/// Blocks a message of `len_bytes` compresses into.
///
/// The empty message is **one** block, not zero: `finalize_digest` always
/// compresses, so `blake3_chain(b"")` is one compression over an all-zero block
/// with `block_len = 0`.
pub const fn num_blocks(len_bytes: usize) -> usize {
    if len_bytes == 0 {
        1
    } else {
        len_bytes.div_ceil(BLOCK_LEN)
    }
}

/// The flags of block `index` of an `n`-block message.
///
/// `CHUNK_START` on the first, `CHUNK_END | ROOT` on the last, both on a
/// single-block message — which is why a 64-byte Merkle parent carries
/// [`FLAGS_ONE_BLOCK`] and an interior block carries nothing at all.
pub const fn block_flags(index: usize, num_blocks: usize) -> u32 {
    let start = if index == 0 { CHUNK_START } else { 0 };
    let end = if index + 1 == num_blocks {
        CHUNK_END | ROOT
    } else {
        0
    };
    start | end
}

/// The `block_len` of block `index` of a `len_bytes` message: a full block
/// except on the last, which carries the true remaining byte count.
///
/// Zero only for the empty message, whose single block is entirely padding.
pub const fn block_len_of(index: usize, len_bytes: usize) -> u32 {
    if index + 1 == num_blocks(len_bytes) {
        (len_bytes - BLOCK_LEN * index) as u32
    } else {
        BLOCK_LEN as u32
    }
}

/// [`Blake3Chain`] as a one-shot over a byte slice.
///
/// The streaming type and this agree by construction — this *is* the streaming
/// type, fed once.
pub fn blake3_chain(data: &[u8]) -> [u8; 32] {
    blake3_chain_rounds(data, BLAKE3_ROUNDS)
}

/// [`blake3_chain`] with the round count as an argument.
///
/// The round count is the only parameter, exactly as in
/// [`blake3_compress_rounds`] and for the same reason: at
/// [`BLAKE3_STANDARD_ROUNDS`](super::BLAKE3_STANDARD_ROUNDS) the result is the
/// `blake3` crate's, which certifies this whole code path — the block
/// splitting, the padding, the flag schedule, the `block_len`.
pub fn blake3_chain_rounds(data: &[u8], rounds: usize) -> [u8; 32] {
    let mut chain = Blake3Chain::with_rounds(rounds);
    chain.update(data);
    chain.finalize_digest()
}

/// The chain's single entry into the compression function: the interior step
/// and the finalization both go through here. `t` is not a parameter: the
/// construction is a single chunk that never ends, so the counter is 0 at every
/// block (§1.7).
fn compress_block(
    cv: &[u32; 8],
    block: &[u32; 16],
    block_len: u32,
    flags: u32,
    rounds: usize,
) -> [u32; 16] {
    blake3_compress_rounds(cv, block, 0, block_len, flags, rounds)
}

/// The single-chunk BLAKE3 chain as an incremental hasher.
///
/// Implements the `digest` traits, so it drops into the Merkle backends and the
/// transcript anywhere a `D: Digest` is expected — the same way
/// [`PlatformKeccak256`](crate::hash::platform_keccak::PlatformKeccak256) does.
/// That is what lets the batched and paired backends be one hash rather than two
/// implementations that have to be shown to coincide.
///
/// A full block is held rather than compressed until more input arrives, because
/// the final block's flags and `block_len` differ from every other block's and
/// whether a block is final is not known until the message ends.
#[derive(Clone)]
pub struct Blake3Chain {
    /// The chaining value: `IV`, then the truncated output of each compressed
    /// block. Never reset — that is the "single chunk" of the construction.
    cv: [u32; 8],
    /// The pending block, zero-padded. Zeroing on reset is what pads the final
    /// partial block.
    block: [u8; BLOCK_LEN],
    /// Bytes of `block` that are message, `0..=BLOCK_LEN`.
    block_len: usize,
    /// Whether any block has been compressed yet — i.e. whether the pending
    /// block still carries `CHUNK_START`.
    started: bool,
    /// Rounds. [`BLAKE3_ROUNDS`] for every production instance; see
    /// [`Self::with_rounds`].
    rounds: usize,
}

impl Default for Blake3Chain {
    fn default() -> Self {
        Self::with_rounds(BLAKE3_ROUNDS)
    }
}

impl Blake3Chain {
    /// A hasher at the crate-global [`BLAKE3_ROUNDS`]. The only constructor any
    /// production path uses; [`Default`] and `Digest::new` are this.
    pub fn new() -> Self {
        Self::default()
    }

    /// A hasher at an explicit round count.
    ///
    /// **For anchoring and known-answer tests only.** The production round count
    /// is a compile-time crate-global on purpose — a per-instance one would let a
    /// single build commit under two different hashes, which is the failure the
    /// `SOCKET_ROUNDS == BLAKE3_ROUNDS` assertion in `prover` exists to prevent.
    pub fn with_rounds(rounds: usize) -> Self {
        Self {
            cv: BLAKE3_IV,
            block: [0u8; BLOCK_LEN],
            block_len: 0,
            started: false,
            rounds,
        }
    }

    /// The pending block as 16 little-endian message words.
    fn block_words(&self) -> [u32; 16] {
        core::array::from_fn(|i| {
            u32::from_le_bytes([
                self.block[4 * i],
                self.block[4 * i + 1],
                self.block[4 * i + 2],
                self.block[4 * i + 3],
            ])
        })
    }

    /// The pending block's flags. `CHUNK_START` while nothing has been
    /// compressed yet; `CHUNK_END | ROOT` when this is the message's last block.
    ///
    /// The streaming form of [`block_flags`] — `started` is "index > 0" and
    /// `is_final` is "index + 1 == n" — reached through it rather than beside
    /// it, so the closed form the eDSL emitter reads cannot drift from the one
    /// this hasher runs.
    fn flags(&self, is_final: bool) -> u32 {
        let index = usize::from(self.started);
        let num_blocks = if is_final { index + 1 } else { index + 2 };
        block_flags(index, num_blocks)
    }

    /// Fold the pending block — known not to be the last — into the chaining
    /// value, and clear the block so the next one is zero-padded.
    fn compress_pending(&mut self) {
        let out = compress_block(
            &self.cv,
            &self.block_words(),
            BLOCK_LEN as u32,
            self.flags(false),
            self.rounds,
        );
        self.cv.copy_from_slice(&out[..8]);
        self.block = [0u8; BLOCK_LEN];
        self.block_len = 0;
        self.started = true;
    }

    /// Absorb more message. Identical results for any split of the same bytes —
    /// `streaming_splits_agree_with_one_shot`.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            // Only now is the pending block known not to be the last one.
            if self.block_len == BLOCK_LEN {
                self.compress_pending();
            }
            let take = (BLOCK_LEN - self.block_len).min(input.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
        }
    }

    /// The 32-byte digest: one final compression over the pending block, with
    /// the true byte count as `block_len` and `CHUNK_END | ROOT` set.
    ///
    /// The empty message takes this path with an all-zero block and
    /// `block_len = 0`, which is one compression, not zero — and is what
    /// `blake3::hash(b"")` is at 7 rounds.
    pub fn finalize_digest(&self) -> [u8; 32] {
        let out = compress_block(
            &self.cv,
            &self.block_words(),
            self.block_len as u32,
            self.flags(true),
            self.rounds,
        );
        let mut digest = [0u8; 32];
        for i in 0..8 {
            digest[4 * i..4 * i + 4].copy_from_slice(&out[i].to_le_bytes());
        }
        digest
    }
}

/// The chain's whole state between two `update` calls, past its round count:
/// the chaining value, the pending block as 16 little-endian words (zero past
/// `block_len`), the pending byte count and whether a block was compressed.
///
/// What a consumer that resumes the transcript after a known prefix carries
/// (route 2's front seed): the chain is one chunk at every length, so this is
/// the hash's entire state after any prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainMidstate {
    pub cv: [u32; 8],
    pub block: [u32; 16],
    pub block_len: usize,
    pub started: bool,
}

impl Blake3Chain {
    /// The state after the bytes absorbed so far ([`ChainMidstate`]).
    pub fn midstate(&self) -> ChainMidstate {
        ChainMidstate {
            cv: self.cv,
            block: self.block_words(),
            block_len: self.block_len,
            started: self.started,
        }
    }

    /// A hasher at `rounds` in the state `m`, or `None` when `m` is malformed:
    /// a pending count above 64, a nonzero byte at or past it, a chaining value
    /// other than the IV before any block was compressed, or an empty pending
    /// block after one was (`update` compresses a full block only when more
    /// input follows, so it never leaves that state).
    ///
    /// It does NOT show that `m` is reachable: once a block was compressed any
    /// chaining value is accepted. The caller vouches for the state (route 2:
    /// a test resuming from a seed it computed from a known prefix), so this is
    /// never to be applied to proof data.
    pub fn from_midstate_rounds(m: &ChainMidstate, rounds: usize) -> Option<Self> {
        if m.block_len > BLOCK_LEN
            || (!m.started && m.cv != BLAKE3_IV)
            || (m.started && m.block_len == 0)
        {
            return None;
        }
        let mut block = [0u8; BLOCK_LEN];
        for (i, w) in m.block.iter().enumerate() {
            block[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        if block[m.block_len..].iter().any(|&b| b != 0) {
            return None;
        }
        Some(Self {
            cv: m.cv,
            block,
            block_len: m.block_len,
            started: m.started,
            rounds,
        })
    }
}

/// ★ A 64-byte Merkle parent in ONE compression, with no sponge around it.
///
/// **This is exact because** a 64-byte message is a
/// single block, first and last at once, so `Blake3Chain::hash(left ‖ right)`
/// IS `compress(IV, left‖right, t = 0, block_len = 64, FLAGS_ONE_BLOCK)`. This
/// computes that directly — no `Blake3Chain` object, no incremental absorb, no
/// per-byte copy into a pending block, no runtime decision about which flags a
/// block carries.
///
/// It goes through [`compress_block`], the one compression every other block in
/// this file uses.
pub fn blake3_parent_rounds(left: &[u8; 32], right: &[u8; 32], rounds: usize) -> [u8; 32] {
    // Same little-endian word packing as `block_words`, over the concatenation.
    let byte = |i: usize| if i < 32 { left[i] } else { right[i - 32] };
    let block: [u32; 16] = core::array::from_fn(|i| {
        u32::from_le_bytes([
            byte(4 * i),
            byte(4 * i + 1),
            byte(4 * i + 2),
            byte(4 * i + 3),
        ])
    });
    let out = compress_block(
        &BLAKE3_IV,
        &block,
        BLOCK_LEN as u32,
        FLAGS_ONE_BLOCK,
        rounds,
    );
    let mut digest = [0u8; 32];
    for i in 0..8 {
        digest[4 * i..4 * i + 4].copy_from_slice(&out[i].to_le_bytes());
    }
    digest
}

/// [`blake3_parent_rounds`] at the crate-global round count.
pub fn blake3_parent(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    blake3_parent_rounds(left, right, BLAKE3_ROUNDS)
}

impl HashMarker for Blake3Chain {}

impl OutputSizeUser for Blake3Chain {
    type OutputSize = digest::typenum::U32;
}

impl Update for Blake3Chain {
    fn update(&mut self, data: &[u8]) {
        Blake3Chain::update(self, data);
    }
}

impl FixedOutput for Blake3Chain {
    fn finalize_into(self, out: &mut Output<Self>) {
        out.copy_from_slice(&self.finalize_digest());
    }
}

impl Reset for Blake3Chain {
    fn reset(&mut self) {
        *self = Self::with_rounds(self.rounds);
    }
}

impl FixedOutputReset for Blake3Chain {
    fn finalize_into_reset(&mut self, out: &mut Output<Self>) {
        out.copy_from_slice(&self.finalize_digest());
        Reset::reset(self);
    }
}

/// ★ [`Blake3Chain`] pinned at **7 rounds** — standard BLAKE3.
///
/// Configurations that must name standard BLAKE3 explicitly (the WHIR base
/// proof's BLAKE3 arm, `multilinear::whir_hash`) use this type: `Digest::new`
/// here is `Blake3Chain::with_rounds(7)`, and so is every reset.
///
/// For a message of at most 1024 bytes it is `blake3::hash`
/// (`blake3_std_is_the_blake3_crate`). Past one chunk it keeps the chain's own
/// framing (one chunk that never ends), as [`Blake3Chain`] does.
#[derive(Clone)]
pub struct Blake3Std(Blake3Chain);

impl Default for Blake3Std {
    fn default() -> Self {
        Self(Blake3Chain::with_rounds(super::BLAKE3_STANDARD_ROUNDS))
    }
}

impl Blake3Std {
    /// A fresh 7-round hasher.
    pub fn new() -> Self {
        Self::default()
    }

    /// The 32-byte digest of the message absorbed so far.
    pub fn finalize_digest(&self) -> [u8; 32] {
        self.0.finalize_digest()
    }

    /// The state after the bytes absorbed so far ([`Blake3Chain::midstate`]).
    pub fn midstate(&self) -> ChainMidstate {
        self.0.midstate()
    }

    /// A 7-round hasher in the state `m` ([`Blake3Chain::from_midstate_rounds`]).
    pub fn from_midstate(m: &ChainMidstate) -> Option<Self> {
        Blake3Chain::from_midstate_rounds(m, super::BLAKE3_STANDARD_ROUNDS).map(Self)
    }
}

impl HashMarker for Blake3Std {}

impl OutputSizeUser for Blake3Std {
    type OutputSize = digest::typenum::U32;
}

impl Update for Blake3Std {
    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
}

impl FixedOutput for Blake3Std {
    fn finalize_into(self, out: &mut Output<Self>) {
        out.copy_from_slice(&self.0.finalize_digest());
    }
}

impl Reset for Blake3Std {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl FixedOutputReset for Blake3Std {
    fn finalize_into_reset(&mut self, out: &mut Output<Self>) {
        out.copy_from_slice(&self.0.finalize_digest());
        Reset::reset(self);
    }
}

/// The message the KAT table is taken over, at a given length.
///
/// Byte `i` is `37i + 11 (mod 256)`: every length is a different message, no
/// byte value repeats within a block, and it is the same generator the existing
/// compression-level anchor in `prover::lfm::blake3` uses.
pub const fn kat_message_byte(i: usize) -> u8 {
    (i as u8).wrapping_mul(37).wrapping_add(11)
}

/// The chain known-answer lengths, in order, and what
/// each one discriminates: the empty message is one block (0); `block_len` is
/// the true length and the tail is zero-padded (1, 31, 63); a 64-byte message is
/// the parent form (64); the chain's first step moves `CHUNK_END | ROOT` off
/// block 0 (65); an exact multiple of 64 emits no spurious final block (128);
/// interior blocks carry no flags (192, 256, 1024); and 1088 is the first length
/// past one chunk, where this construction leaves standard BLAKE3 (1088).
pub const CHAIN_KAT_LENS: [usize; 12] = [0, 1, 31, 63, 64, 65, 127, 128, 192, 256, 1024, 1088];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::blake3::BLAKE3_STANDARD_ROUNDS;

    /// ★ The parent specialization is the streaming path, byte for byte.
    ///
    /// This is the gate the specialization needs: it exists only to skip the
    /// sponge, so the one thing that must never differ is the answer. Driven
    /// over inputs that move every word — including the all-zero and all-0xff
    /// corners, where a wrong flag or a swapped operand is easiest to miss.
    #[test]
    fn the_parent_specialization_equals_the_streaming_path() {
        let pattern = |seed: u8| -> [u8; 32] {
            core::array::from_fn(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        };
        let cases: [([u8; 32], [u8; 32]); 6] = [
            ([0u8; 32], [0u8; 32]),
            ([0xffu8; 32], [0xffu8; 32]),
            ([0u8; 32], [0xffu8; 32]),
            (pattern(0), pattern(1)),
            (pattern(7), pattern(200)),
            (pattern(1), pattern(0)),
        ];
        let rounds = BLAKE3_STANDARD_ROUNDS;
        for (i, (l, r)) in cases.iter().enumerate() {
            let mut streamed = Blake3Chain::with_rounds(rounds);
            streamed.update(l);
            streamed.update(r);
            assert_eq!(
                blake3_parent_rounds(l, r, rounds),
                streamed.finalize_digest(),
                "case {i}: the specialization must be the streaming digest of \
                 the two concatenated nodes"
            );
        }

        // NON-VACUITY: swapping the operands must move the digest, or the test
        // above would pass for a function that ignored its inputs.
        let (l, r) = (pattern(3), pattern(9));
        assert_ne!(
            blake3_parent_rounds(&l, &r, rounds),
            blake3_parent_rounds(&r, &l, rounds),
            "the parent must not be symmetric in its operands"
        );
    }
    use alloc::vec::Vec;

    fn message(len: usize) -> Vec<u8> {
        (0..len).map(kat_message_byte).collect()
    }

    /// ★ **The external anchor.** At 7 rounds this construction is the `blake3`
    /// crate's hash, for every message length up to one full chunk — no oracle,
    /// no JSON, no transcription.
    ///
    /// The range is what makes it worth more than a compression-level anchor:
    /// it pins the block splitting, the zero padding, the `block_len` of the
    /// final block, the `CHUNK_START`/`CHUNK_END`/`ROOT` schedule and the
    /// little-endian digest read-back, at every boundary those can be wrong at.
    #[test]
    fn seven_round_chain_is_the_blake3_crate() {
        for len in 0..=1024usize {
            let msg = message(len);
            assert_eq!(
                blake3_chain_rounds(&msg, BLAKE3_STANDARD_ROUNDS),
                *blake3::hash(&msg).as_bytes(),
                "the 7-round chain must equal the blake3 crate at length {len}"
            );
        }
    }

    /// ★ [`Blake3Std`] is the `blake3` crate up to one chunk, through the
    /// `Digest` interface its users call, a reset included.
    #[test]
    fn blake3_std_is_the_blake3_crate() {
        use digest::Digest;
        let mut reused = <Blake3Std as Digest>::new();
        for len in [0usize, 1, 31, 40, 41, 63, 64, 65, 128, 384, 512, 1024] {
            let msg = message(len);
            let want = *blake3::hash(&msg).as_bytes();
            let got: [u8; 32] = <Blake3Std as Digest>::digest(&msg).into();
            assert_eq!(got, want, "one-shot, length {len}");
            Digest::update(&mut reused, &msg);
            let again: [u8; 32] = reused.finalize_reset().into();
            assert_eq!(again, want, "after a reset, length {len}");
        }
        // Its parent is the 7-round parent, not the build's.
        let (l, r) = ([3u8; 32], [9u8; 32]);
        let mut parent = Blake3Std::new();
        Digest::update(&mut parent, l);
        Digest::update(&mut parent, r);
        assert_eq!(
            parent.finalize_digest(),
            blake3_parent_rounds(&l, &r, BLAKE3_STANDARD_ROUNDS)
        );
    }

    /// ★ **P3, stated as a test.** Past one chunk the construction deliberately
    /// leaves standard BLAKE3 — the standard would start chunk 1 and build a
    /// tree, this keeps chaining. Without this, "we implement the single-chunk
    /// chain" would be an unfalsifiable claim: the anchor above would pass
    /// identically if we had implemented the whole chunk tree instead.
    ///
    /// 1024 is the last length where they agree and 1088 the first block past
    /// it, so the two assertions together locate the divergence exactly.
    #[test]
    fn past_one_chunk_leaves_the_blake3_crate() {
        let last_agreeing = message(1024);
        assert_eq!(
            blake3_chain_rounds(&last_agreeing, BLAKE3_STANDARD_ROUNDS),
            *blake3::hash(&last_agreeing).as_bytes(),
            "1024 bytes is still one chunk and must agree"
        );
        for len in [1025usize, 1088, 2048] {
            let msg = message(len);
            assert_ne!(
                blake3_chain_rounds(&msg, BLAKE3_STANDARD_ROUNDS),
                *blake3::hash(&msg).as_bytes(),
                "past one chunk the constructions must differ, at length {len}"
            );
        }
    }

    /// ★ **P2** — a 64-byte message is exactly the Merkle parent form: one
    /// compression, `h = IV`, `t = 0`, `block_len = 64`, `flags = 0x0B`.
    ///
    /// This is what makes the `StarkHash` two-element invariant hold by
    /// construction, and it is the framing the device kernel implements. Written
    /// out as an explicit compression rather than as "whatever the code does",
    /// so it fails if the flag schedule or the counter moves.
    #[test]
    fn a_sixty_four_byte_message_is_the_parent_form() {
        let left: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7));
        let right: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(31).wrapping_add(3));
        let mut msg = [0u8; 64];
        msg[..32].copy_from_slice(&left);
        msg[32..].copy_from_slice(&right);

        let rounds = BLAKE3_STANDARD_ROUNDS;
        let words: [u32; 16] =
            core::array::from_fn(|i| u32::from_le_bytes(msg[4 * i..4 * i + 4].try_into().unwrap()));
        let out = blake3_compress_rounds(&BLAKE3_IV, &words, 0, 64, FLAGS_ONE_BLOCK, rounds);
        let mut expected = [0u8; 32];
        for i in 0..8 {
            expected[4 * i..4 * i + 4].copy_from_slice(&out[i].to_le_bytes());
        }
        assert_eq!(
            blake3_chain_rounds(&msg, rounds),
            expected,
            "a 64-byte message must be one parent compression"
        );
    }

    /// The `Update` contract: the digest depends on the bytes, not on how they
    /// were handed over. Splits are taken at and either side of every block
    /// boundary, which is where a mis-set `CHUNK_START` or a prematurely
    /// compressed final block would show.
    #[test]
    fn streaming_splits_agree_with_one_shot() {
        for len in [0usize, 1, 63, 64, 65, 127, 128, 129, 200] {
            let msg = message(len);
            let want = blake3_chain(&msg);
            for split in 0..=len {
                let mut chain = Blake3Chain::new();
                chain.update(&msg[..split]);
                chain.update(&msg[split..]);
                assert_eq!(
                    chain.finalize_digest(),
                    want,
                    "length {len} split at {split}"
                );
            }
            // Byte at a time, which crosses every boundary in the smallest
            // possible increments.
            let mut chain = Blake3Chain::new();
            for b in &msg {
                chain.update(&[*b]);
            }
            assert_eq!(chain.finalize_digest(), want, "length {len} byte at a time");
        }
    }

    /// The closed form of the framing, evaluated block by block — what an
    /// emitter that knows the length up front produces.
    fn closed_form_digest(msg: &[u8], flag_schedule: fn(usize, usize) -> u32) -> [u8; 32] {
        let len = msg.len();
        let n = num_blocks(len);
        let mut cv = BLAKE3_IV;
        let mut out = [0u32; 16];
        for i in 0..n {
            let mut block = [0u8; BLOCK_LEN];
            let start = i * BLOCK_LEN;
            let take = len.saturating_sub(start).min(BLOCK_LEN);
            block[..take].copy_from_slice(&msg[start..start + take]);
            let words: [u32; 16] = core::array::from_fn(|k| {
                u32::from_le_bytes(block[4 * k..4 * k + 4].try_into().unwrap())
            });
            out = blake3_compress_rounds(
                &cv,
                &words,
                0,
                block_len_of(i, len),
                flag_schedule(i, n),
                BLAKE3_ROUNDS,
            );
            cv.copy_from_slice(&out[..8]);
        }
        let mut digest = [0u8; 32];
        for i in 0..8 {
            digest[4 * i..4 * i + 4].copy_from_slice(&out[i].to_le_bytes());
        }
        digest
    }

    /// ★ The closed-form schedule IS the streaming hasher's, at every length a
    /// block boundary can be wrong at.
    ///
    /// The Lambda VM's eDSL emitter cannot use [`Blake3Chain`] — it has no
    /// runtime, only a compile-time length — so it emits [`num_blocks`]
    /// compressions parameterized by [`block_flags`] and [`block_len_of`]. This
    /// is the statement that doing so is this hash and not a neighbour of it.
    #[test]
    fn the_streaming_chain_follows_the_closed_form_schedule() {
        for len in [
            0usize, 1, 4, 31, 32, 63, 64, 65, 100, 127, 128, 129, 192, 200, 256, 1024, 1088,
        ] {
            let msg = message(len);
            assert_eq!(
                closed_form_digest(&msg, block_flags),
                blake3_chain(&msg),
                "the closed-form framing must be the chain's, at length {len}"
            );
        }
    }

    /// NEGATIVE CONTROL for the closed form: a schedule that puts
    /// `CHUNK_START` on every block, or `CHUNK_END | ROOT` on the first, must
    /// disagree — otherwise the test above would pass for a construction that
    /// ignores the flags entirely, which is the failure it exists to catch.
    #[test]
    fn a_different_flag_schedule_is_a_different_hash() {
        const fn start_on_every_block(_index: usize, num_blocks: usize) -> u32 {
            block_flags(0, num_blocks + 1) | block_flags(num_blocks - 1, num_blocks)
        }
        const fn end_on_the_first_block(index: usize, num_blocks: usize) -> u32 {
            block_flags(num_blocks - 1 - index, num_blocks)
        }
        // At one block every schedule here coincides, so the controls start at
        // two — which is also the first length where a schedule exists at all.
        for len in [65usize, 128, 200, 1024] {
            let msg = message(len);
            let honest = blake3_chain(&msg);
            assert_eq!(closed_form_digest(&msg, block_flags), honest);
            assert_ne!(
                closed_form_digest(&msg, start_on_every_block),
                honest,
                "CHUNK_START on every block must not be this hash, at length {len}"
            );
            assert_ne!(
                closed_form_digest(&msg, end_on_the_first_block),
                honest,
                "a reversed flag schedule must not be this hash, at length {len}"
            );
        }
    }

    /// **P4** in its cheapest observable form: lengths that share a padded block
    /// must not share a digest. A construction that ignored `block_len` would
    /// collide 31 with 32, and one that ignored the flag schedule would collide
    /// 64 with 65's first block.
    #[test]
    fn lengths_sharing_a_padded_block_do_not_collide() {
        let mut seen: Vec<[u8; 32]> = Vec::new();
        for len in 0..=130usize {
            let digest = blake3_chain(&message(len));
            assert!(
                !seen.contains(&digest),
                "length {len} collides with a shorter message"
            );
            seen.push(digest);
        }
    }

    /// `Reset` really returns to the initial state, including the pending block
    /// and the `CHUNK_START` flag — a reset that kept `started` set would hash
    /// the next message under the wrong flags.
    #[test]
    fn reset_returns_to_the_initial_state() {
        let mut chain = Blake3Chain::new();
        chain.update(&message(100));
        Reset::reset(&mut chain);
        chain.update(&message(7));
        assert_eq!(chain.finalize_digest(), blake3_chain(&message(7)));
    }

    /// Past one chunk, `Blake3Std` is the `blake3` crate's own chunk state run
    /// past `CHUNK_LEN` and finalized as the root: an external anchor for the
    /// one-chunk chain beyond the 1,024 bytes where it is `blake3::hash`, at the
    /// joint leaves' lengths (1,088 / 1,600 / 2,112 bytes), at a final
    /// polynomial's transcript segment (32 + 512·24 bytes) and at lengths that
    /// end mid-block. The crate's chunk state counts its blocks in a `u8` and
    /// asserts the chunk length in debug builds, so this runs in release builds
    /// (as CI runs this crate's tests) and below 256 blocks.
    #[test]
    fn past_one_chunk_blake3_std_is_the_crates_chunk_state_run_on() {
        if cfg!(debug_assertions) {
            return;
        }
        for &len in &[1025usize, 1088, 1600, 2112, 4097, 12_320, 16_320, 16_383] {
            let msg = message(len);
            #[allow(deprecated)]
            let anchor = *blake3::guts::ChunkState::new(0)
                .update(&msg)
                .finalize(true)
                .as_bytes();
            let ours: [u8; 32] = <Blake3Std as digest::Digest>::digest(&msg).into();
            assert_eq!(ours, anchor, "Blake3Std at {len} bytes");
            assert_eq!(
                blake3_chain_rounds(&msg, crate::hash::blake3::BLAKE3_STANDARD_ROUNDS),
                anchor,
                "the chain at {len} bytes"
            );
            assert_ne!(
                anchor,
                *blake3::hash(&msg).as_bytes(),
                "not the crate's tree at {len} bytes"
            );
        }
    }

    /// The `digest` route and the free function are the same hash — the backends
    /// reach this type through `Digest`, the KATs above through `blake3_chain`.
    #[test]
    fn the_digest_trait_route_agrees_with_the_free_function() {
        use digest::Digest;
        for len in [0usize, 1, 64, 65, 200] {
            let msg = message(len);
            let mut hasher = <Blake3Chain as Digest>::new();
            Digest::update(&mut hasher, &msg);
            let via_digest: [u8; 32] = Digest::finalize(hasher).into();
            assert_eq!(via_digest, blake3_chain(&msg), "length {len}");
        }
    }
}
