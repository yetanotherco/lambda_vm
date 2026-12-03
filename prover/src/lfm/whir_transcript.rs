//! Replay the WHIR Fiat–Shamir transcript inside the machine. The emitter tracks absorbs and output
//! cursors so the program reproduces the host schedule.
//!
//! RPX uses `DefaultTranscript<E, RpxTranscriptHash>`. Each squeeze hashes the buffer, clears it
//! and reabsorbs the digest. Candidates are canonical felt lanes in order. Big-endian serialization
//! and parsing cancel for runtime values on eight-byte boundaries. Pack constant runs in eight-byte
//! groups with low-side zero padding. [`WhirTranscript::absorb_felts`] rejects a runtime value that
//! would straddle groups; the statement provides alignment padding.
//!
//! Poseidon1 follows `P1Transcript` through [`P1SpongeVar`]. `append_bytes` emits the call's length
//! and its big-endian felt groups. Preserve each call boundary so roots, nonces and constants get
//! their own length. Field elements enter as coordinates.
//!
//! BLAKE3 follows `Blake3StdTranscriptHash` through [`TranscriptReplay`]. It reverses the squeeze
//! and consumes two candidates per coordinate. Stream canonical field values and nonces big-endian,
//! and stream byte digest lanes little-endian. The byte packer splices runtime halves at an
//! unaligned cursor.

use crate::tables::types::{FE, FEE};

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::edsl::{WrapDigest, WrapHash};
use super::p1w16_emit::P1SpongeVar;
use super::transcript_replay::TranscriptReplay;

/// Felts a squeeze hands out before it must refill — `SQUEEZE_LEN / 8` in the
/// host's bytes (`default_transcript.rs:19`).
pub const CANDIDATES_PER_SQUEEZE: usize = 4;

/// Coordinates in a cubic extension element, one candidate each.
pub const COORDINATES_PER_EXT: usize = 3;

/// Bytes one felt occupies in the sponge's stream.
const BYTES_PER_FELT: usize = 8;

/// Words a byte hash's 32-byte digest occupies: two of four `u32` lanes.
const BYTE_DIGEST_WORDS: usize = super::layout::blake3::DIGEST_WORDS;

/// The WHIR transcript, replayed. A clone is a fork: the host's
/// `transcript.clone()`, as the block's per-group forks take it.
#[derive(Default, Clone)]
pub struct WhirTranscript {
    /// Constant bytes absorbed but not yet packed into felts. Only a trailing
    /// run of constants can be pending: any runtime absorb flushes.
    pending: Vec<u8>,
    /// Felts absorbed since the last squeeze, in order.
    buf: Vec<Felt>,
    /// The last squeeze's four lanes, and how many have been handed out.
    /// `out_pos == CANDIDATES_PER_SQUEEZE` means "empty, squeeze to refill",
    /// which is also what every absorb resets it to.
    out: Option<[Felt; CANDIDATES_PER_SQUEEZE]>,
    out_pos: usize,
    /// Squeezes emitted, for the cost pins.
    squeezes: usize,
    /// The Poseidon1 sponge, when the builder verifies a Poseidon1 base: every
    /// call below goes to it and the byte buffer above stays empty.
    p1: Option<P1Arm>,
    /// The BLAKE3 byte sponge, when the builder verifies a 7-round BLAKE3
    /// base (the module doc's "The BLAKE3 arm"): every call below goes to it
    /// and the felt buffer above stays empty.
    bytes: Option<TranscriptReplay>,
}

/// The Poseidon1 arm's state: the sponge, and constant lanes absorbed by a
/// call that has no builder ([`WhirTranscript::absorb_const_bytes`]), put in
/// order before anything else touches the sponge. Putting a lane later is the
/// same stream: the sponge is a function of its lanes' order alone.
#[derive(Clone)]
struct P1Arm {
    sponge: P1SpongeVar,
    consts: Vec<FE>,
}

impl P1Arm {
    fn ready(&mut self, b: &mut LfmBuilder) -> &mut P1SpongeVar {
        for v in self.consts.drain(..) {
            self.sponge.put_const(b, v);
        }
        &mut self.sponge
    }
}

impl WhirTranscript {
    /// `DefaultTranscript::new(&[])` — the empty seed is absorbed, which
    /// appends nothing and invalidates the (already empty) output buffer.
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
            buf: Vec::new(),
            out: None,
            out_pos: CANDIDATES_PER_SQUEEZE,
            squeezes: 0,
            p1: None,
            bytes: None,
        }
    }

    /// Start the configured WHIR transcript. Poseidon1 and BLAKE3 start empty, matching their host
    /// `WhirHash::sponge` implementations.
    pub fn for_builder(b: &mut LfmBuilder) -> Self {
        let mut t = Self::new();
        match b.wrap_hash() {
            WrapHash::Poseidon1 => {
                t.p1 = Some(P1Arm {
                    sponge: P1SpongeVar::new(b),
                    consts: Vec::new(),
                });
            }
            WrapHash::Blake3 => t.bytes = Some(TranscriptReplay::new(&[])),
            WrapHash::Keccak | WrapHash::Algebraic => {}
        }
        t
    }

    /// Whether this transcript replays the BLAKE3 byte sponge.
    pub fn is_bytes(&self) -> bool {
        self.bytes.is_some()
    }

    /// Append a constant byte run. Poseidon1 prefixes its length for this call, while BLAKE3
    /// appends the raw bytes.
    pub fn absorb_const_bytes(&mut self, bytes: &[u8]) {
        if let Some(arm) = &mut self.p1 {
            arm.consts.push(FE::from(bytes.len() as u64));
            arm.consts.extend(const_byte_felts(bytes));
            return;
        }
        if let Some(t) = &mut self.bytes {
            t.append_const_bytes(bytes);
            return;
        }
        self.pending.extend_from_slice(bytes);
        self.invalidate();
    }

    /// Absorb runtime felts. RPX requires the preceding constants to end at a felt boundary.
    /// Poseidon1 absorbs field lanes without a length; BLAKE3 streams eight big-endian bytes per
    /// felt.
    pub fn absorb_felts(&mut self, b: &mut LfmBuilder, felts: &[Felt]) {
        if let Some(arm) = &mut self.p1 {
            let sponge = arm.ready(b);
            for felt in felts {
                sponge.put_felt(b, *felt);
            }
            return;
        }
        if let Some(t) = &mut self.bytes {
            for felt in felts {
                let halves = super::transcript_replay::felt_be_halves(b, *felt);
                append_runtime_halves(t, &halves);
            }
            return;
        }
        assert_eq!(
            self.pending.len() % BYTES_PER_FELT,
            0,
            "a runtime value must start on a felt boundary — {} constant bytes are pending, \
             which is {} short. The statement's computed padding is what guarantees this; \
             emitting a byte shift here instead is the bug class that is correct on a fixture \
             and wrong on a block.",
            self.pending.len(),
            BYTES_PER_FELT - self.pending.len() % BYTES_PER_FELT
        );
        self.flush_pending(b);
        self.buf.extend_from_slice(felts);
        self.invalidate();
    }

    /// `append_field_element` of a cubic extension element: its three
    /// coordinates, big-endian and in order, are three felts of the stream.
    pub fn absorb_ext(&mut self, b: &mut LfmBuilder, value: Ext) {
        let lanes = b.unpack(value.as_cell());
        self.absorb_felts(b, &lanes[..COORDINATES_PER_EXT]);
    }

    /// `append_bytes(root, 32)`: a commitment is four canonical felts, big-endian
    /// (`digest_to_commitment`, `rpx/mod.rs:428`).
    pub fn absorb_digest(&mut self, b: &mut LfmBuilder, digest: Cell) {
        self.absorb_root(b, WrapDigest::from_cell(digest));
    }

    /// `append_bytes(root, 32)` of a commitment in the builder's digest width:
    /// one cell of four felts, or under BLAKE3 two words of `u32` lanes.
    pub fn absorb_root(&mut self, b: &mut LfmBuilder, digest: WrapDigest) {
        let lanes: Vec<[Felt; 4]> = digest.iter().map(|cell| b.unpack(*cell)).collect();
        self.absorb_digest_lanes(b, &lanes);
    }

    /// `append_bytes(root, 32)` of a root already unpacked into its four lanes.
    pub fn absorb_root_lanes(&mut self, b: &mut LfmBuilder, lanes: &[Felt; 4]) {
        self.absorb_digest_lanes(b, std::slice::from_ref(lanes));
    }

    /// Absorb one 32-byte root. Felt hashes use four big-endian felts and BLAKE3 uses eight
    /// little-endian halves.
    pub fn absorb_digest_lanes(&mut self, b: &mut LfmBuilder, lanes: &[[Felt; 4]]) {
        if let Some(t) = &mut self.bytes {
            assert_eq!(
                lanes.len(),
                BYTE_DIGEST_WORDS,
                "a BLAKE3 digest is two words of u32 lanes"
            );
            let halves: Vec<Felt> = lanes.iter().flatten().copied().collect();
            append_runtime_halves(t, &halves);
            return;
        }
        assert_eq!(
            lanes.len(),
            1,
            "a felt-sponge digest is one cell of four felts"
        );
        self.absorb_byte_felts(b, DIGEST_FELTS * BYTES_PER_FELT, &lanes[0]);
    }

    /// `append_bytes(&nonce.to_be_bytes())`: eight big-endian bytes, one felt.
    pub fn absorb_nonce(&mut self, b: &mut LfmBuilder, nonce: Felt) {
        self.absorb_byte_felts(b, BYTES_PER_FELT, &[nonce]);
    }

    /// One `append_bytes` of the canonical big-endian bytes of `felts`, eight
    /// a felt (a W-LFM statement's public word is four): under Poseidon1 the
    /// length then the felts, under RPX the felts, under BLAKE3 the bytes.
    pub fn absorb_be_felts(&mut self, b: &mut LfmBuilder, felts: &[Felt]) {
        self.absorb_byte_felts(b, BYTES_PER_FELT * felts.len(), felts);
    }

    /// One `append_bytes` of `len` RUNTIME bytes that are exactly `felts`, big-
    /// endian: the felts on the byte arm, the length and then the felts under
    /// Poseidon1.
    fn absorb_byte_felts(&mut self, b: &mut LfmBuilder, len: usize, felts: &[Felt]) {
        if let Some(arm) = &mut self.p1 {
            arm.consts.push(FE::from(len as u64));
        }
        self.absorb_felts(b, felts);
    }

    /// Hash, clear and reabsorb the digest to refill. Keep the reabsorption: without it successive
    /// draws can repeat, even if the first pinned value matches. BLAKE3 draws use
    /// [`Self::sample_ext`] and [`Self::sample_u64_pow2`].
    pub fn squeeze(&mut self, b: &mut LfmBuilder) -> [Felt; CANDIDATES_PER_SQUEEZE] {
        assert!(
            self.bytes.is_none(),
            "a BLAKE3 squeeze is bytes, not four felts: draw through sample_ext / sample_u64_pow2"
        );
        if let Some(arm) = &mut self.p1 {
            // Four candidates: the Poseidon1 sponge squeezes lanes, not digests.
            let sponge = arm.ready(b);
            return core::array::from_fn(|_| sponge.squeeze(b));
        }
        let felts = self.felts_now(b);
        let digest = WrapHash::Algebraic.leaf_hash(b, &felts);
        let lanes = b.unpack(digest.cells()[0]);
        self.pending.clear();
        self.buf = lanes.to_vec();
        self.out = Some(lanes);
        self.out_pos = 0;
        self.squeezes += 1;
        lanes
    }

    /// `next_sample_u64` — one candidate, refilling with a squeeze when the
    /// buffer is spent. A candidate is a squeeze lane: `digest_to_commitment`
    /// writes felt `i` as the big-endian bytes `8i..8i+8` and the sampler reads
    /// exactly those with `from_be_bytes`, so the two conversions cancel.
    pub fn next_candidate(&mut self, b: &mut LfmBuilder) -> Felt {
        assert!(
            self.bytes.is_none(),
            "a BLAKE3 candidate is a 64-bit integer, not a felt: draw through sample_ext / \
             sample_u64_pow2"
        );
        if let Some(arm) = &mut self.p1 {
            return arm.ready(b).squeeze(b);
        }
        if self.out.is_none() || self.out_pos >= CANDIDATES_PER_SQUEEZE {
            self.squeeze(b);
        }
        let lane = self.out.expect("a squeeze just filled the buffer")[self.out_pos];
        self.out_pos += 1;
        lane
    }

    /// Draw three coordinates. Felt sponge lanes are already canonical. BLAKE3 consumes two
    /// candidates per coordinate, and [`TranscriptReplay::sample_felt`] rejects only if both miss,
    /// where the host would draw again.
    pub fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
        if let Some(t) = &mut self.bytes {
            return t.sample_ext(b);
        }
        let a0 = self.next_candidate(b);
        let a1 = self.next_candidate(b);
        let a2 = self.next_candidate(b);
        b.pack_ext(a0, a1, a2)
    }

    /// Sample the low `nbits` for the Merkle walk. The power-of-two bound gives threshold zero. On
    /// BLAKE3 the requested bits are in the low `u32` half.
    pub fn sample_u64_pow2(&mut self, b: &mut LfmBuilder, nbits: usize) -> Vec<Bit> {
        if let Some(t) = &mut self.bytes {
            return t.sample_u64_pow2(b, nbits);
        }
        let candidate = self.next_candidate(b);
        b.bit_dec(candidate, nbits)
    }

    /// Observe the state for grinding without advancing the transcript. A subsequent squeeze still
    /// hashes the same buffer plus new absorbs. Use [`Self::state_digest`] for the two-word BLAKE3
    /// digest.
    pub fn state(&mut self, b: &mut LfmBuilder) -> Cell {
        assert!(
            self.bytes.is_none(),
            "a BLAKE3 state is two words: read it with state_digest"
        );
        self.state_digest(b)[0]
    }

    /// `state()` in the builder's digest width: one cell under the felt
    /// sponges, two words of `u32` lanes under BLAKE3 (`Blake3Std` over the
    /// segment, unreversed: production finalizes a clone, with no reversal).
    pub fn state_digest(&mut self, b: &mut LfmBuilder) -> WrapDigest {
        if let Some(t) = &mut self.bytes {
            return t.state(b);
        }
        if let Some(arm) = &mut self.p1 {
            return WrapDigest::from_cell(arm.ready(b).digest(b));
        }
        let felts = self.felts_now(b);
        WrapHash::Algebraic.leaf_hash(b, &felts)
    }

    /// Whether a runtime absorb here starts on a 4-byte boundary of the
    /// BLAKE3 segment, where its halves go in as they stand: off one, each is
    /// spliced byte by byte ([`append_runtime_halves`]). Always under the
    /// felt sponges, which take whole felts.
    pub fn on_word_boundary(&self) -> bool {
        self.bytes
            .as_ref()
            .is_none_or(|t| t.segment_len().is_multiple_of(4))
    }

    /// Squeezes emitted so far.
    pub fn squeezes(&self) -> usize {
        self.squeezes
    }

    /// Emit-time output position, for tests that pin the consumption schedule.
    pub fn out_pos(&self) -> usize {
        self.out_pos
    }

    /// Read buffered felts followed by the pending constants packed as in `sponge_leaf_bytes`.
    /// Preserve the pending run so later absorbs can extend a partial group.
    fn felts_now(&self, b: &mut LfmBuilder) -> Vec<Felt> {
        let mut felts = self.buf.clone();
        felts.extend(pack_const_bytes(b, &self.pending));
        felts
    }

    /// Moves the pending constants into the felt buffer. Only called where the
    /// run is known to end on a felt boundary, so no group is left partial.
    fn flush_pending(&mut self, b: &mut LfmBuilder) {
        if self.pending.is_empty() {
            return;
        }
        let packed = pack_const_bytes(b, &self.pending);
        self.pending.clear();
        self.buf.extend(packed);
    }

    /// Every absorb drops the buffered squeeze output, so a challenge can never
    /// predate the input it must depend on (`default_transcript.rs:206-210`).
    fn invalidate(&mut self) {
        self.out_pos = CANDIDATES_PER_SQUEEZE;
    }
}

/// Append BLAKE3 halves directly when aligned. The byte packer splices them when a constant run
/// leaves the cursor unaligned.
fn append_runtime_halves(t: &mut TranscriptReplay, halves: &[Felt]) {
    if t.segment_len().is_multiple_of(4) {
        t.append_halves(halves);
    } else {
        t.append_halves_misaligned(halves);
    }
}

/// Constant bytes as the felts `sponge_leaf_bytes` would read: 8-byte
/// BIG-endian groups, the trailing partial group zero-extended on the LOW side
/// (`rpx/mod.rs:396-406` writes the available bytes at the FRONT of a zeroed
/// eight-byte buffer, so the missing ones are the low bytes).
fn pack_const_bytes(b: &mut LfmBuilder, bytes: &[u8]) -> Vec<Felt> {
    const_byte_felts(bytes)
        .into_iter()
        .map(|felt| b.felt_const(felt))
        .collect()
}

/// The values [`pack_const_bytes`] interns: `rpx::felts_from_bytes`, the rule
/// both sponges read bytes by.
fn const_byte_felts(bytes: &[u8]) -> Vec<FE> {
    bytes
        .chunks(BYTES_PER_FELT)
        .map(|group| {
            let mut whole = [0u8; BYTES_PER_FELT];
            whole[..group.len()].copy_from_slice(group);
            FE::from(u64::from_be_bytes(whole))
        })
        .collect()
}

/// Count `ceil(felts/4)` packs, `ceil(felts/8)` permutations and one unpack. The empty buffer's
/// zero digest needs only the unpack.
pub const fn squeeze_rows(felts: usize) -> usize {
    felts.div_ceil(4) + felts.div_ceil(8) + 1
}

/// INSTRUCTIONS a `state()` emits over `felts` buffered felts: the same hash
/// without the digest `Unpack`, because the grind consumes the digest as a word.
pub const fn state_rows(felts: usize) -> usize {
    felts.div_ceil(4) + felts.div_ceil(8)
}

/// Count one permutation per rate block via [`super::whir_open::RATE_FELTS`]. The empty hash
/// returns zero.
pub const fn sponge_perms(felts: usize) -> usize {
    felts.div_ceil(super::whir_open::RATE_FELTS)
}

/// INSTRUCTIONS an absorbed extension element or commitment emits: the one
/// `Unpack` that turns the cell into lanes.
pub const fn absorb_unpack_rows() -> usize {
    1
}

/// INSTRUCTIONS `sample_ext` emits beyond its squeezes: one `Pack`.
pub const fn sample_ext_rows() -> usize {
    1
}

/// INSTRUCTIONS `sample_u64_pow2` emits beyond its squeezes: one `BitDec`.
pub const fn sample_u64_rows() -> usize {
    1
}

/// Felts a squeeze's digest occupies when it is re-absorbed: 32 bytes.
pub const DIGEST_FELTS: usize = 4;

/// Start the cost schedule from the caller's transcript state. A nested verifier inherits the
/// statement and earlier tables' absorbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpongeEntry {
    /// Felts the sponge is holding but has not hashed.
    pub buffered_felts: usize,
    /// Candidates of the last squeeze already handed out;
    /// `CANDIDATES_PER_SQUEEZE` means "none in hand, the next draw squeezes".
    pub out_pos: usize,
    /// The Poseidon1 sponge's state instead, when the program verifies a
    /// Poseidon1 base (the two fields above are then unused).
    pub p1: Option<P1SpongeEntry>,
    /// The BLAKE3 byte sponge's state instead, when the program verifies a
    /// 7-round BLAKE3 base (the first two fields are then unused).
    pub bytes: Option<ByteSpongeEntry>,
}

/// Where the BLAKE3 byte sponge stands (`DefaultTranscript<_,
/// Blake3StdTranscriptHash>`): bytes absorbed since the last squeeze, and
/// 64-bit candidates of the last squeeze handed out
/// ([`CANDIDATES_PER_SQUEEZE`] = none in hand).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteSpongeEntry {
    pub segment: usize,
    pub out_pos: usize,
}

/// Bytes a squeeze re-absorbs: its 32 reversed digest bytes.
const SQUEEZE_BYTES: usize = 32;

/// 64-bit candidates one BLAKE3 coordinate draws
/// (`Blake3StdTranscriptHash::CANDIDATES_PER_COORDINATE`).
const BYTE_CANDIDATES_PER_COORDINATE: usize = 2;

/// BLAKE3 compressions a `Blake3Std` hash of `len` bytes costs: one a 64-byte
/// block, and one for the empty message (`chain::num_blocks`).
const fn byte_hash_compressions(len: usize) -> usize {
    crypto::hash::blake3::chain::num_blocks(len)
}

/// Where a Poseidon1 sponge stands (`poseidon1_stark::Transcript`): lanes
/// pending in its rate, and output lanes not yet squeezed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P1SpongeEntry {
    pub pending: usize,
    pub unread: usize,
}

impl SpongeEntry {
    /// `WhirTranscript::new()`, which is `DefaultTranscript::new(&[])`: an empty
    /// buffer and no squeeze in hand (`default_transcript.rs:67-77`).
    pub const fn fresh() -> Self {
        Self {
            buffered_felts: 0,
            out_pos: CANDIDATES_PER_SQUEEZE,
            p1: None,
            bytes: None,
        }
    }

    /// The empty transcript of a program built under `hash`: [`Self::fresh`],
    /// or the empty Poseidon1 sponge (nothing pending, nothing to read).
    pub const fn fresh_for(hash: WrapHash) -> Self {
        match hash {
            WrapHash::Poseidon1 => Self {
                p1: Some(P1SpongeEntry {
                    pending: 0,
                    unread: 0,
                }),
                ..Self::fresh()
            },
            WrapHash::Blake3 => Self {
                bytes: Some(ByteSpongeEntry {
                    segment: 0,
                    out_pos: CANDIDATES_PER_SQUEEZE,
                }),
                ..Self::fresh()
            },
            _ => Self::fresh(),
        }
    }
}

/// Distinguish state observations from squeezes. A state observation leaves the buffer for the next
/// squeeze to hash again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpongeHash {
    /// `sample()`: hash the buffer, hand out four candidates, re-absorb the
    /// digest.
    Squeeze(usize),
    /// `state()`: hash the buffer and leave it alone.
    State(usize),
}

impl SpongeHash {
    pub const fn felts(self) -> usize {
        match self {
            Self::Squeeze(felts) | Self::State(felts) => felts,
        }
    }

    pub const fn rows(self) -> usize {
        match self {
            Self::Squeeze(felts) => squeeze_rows(felts),
            Self::State(felts) => state_rows(felts),
        }
    }

    pub const fn perms(self) -> usize {
        sponge_perms(self.felts())
    }
}

/// The sponge as the SCHEDULE sees it: what it holds and what it has in hand.
///
/// Emits nothing. Every transition is one of the host's
/// (`default_transcript.rs`), named after it.
pub struct SpongeSchedule {
    buffered: usize,
    out_pos: usize,
    hashes: Vec<SpongeHash>,
    /// The Poseidon1 sponge instead, and the permutations it has spent.
    p1: Option<(P1SpongeEntry, usize)>,
    /// The BLAKE3 byte sponge instead, and the compressions it has spent.
    bytes: Option<(ByteSpongeEntry, usize)>,
}

/// Lanes of rate in a Poseidon1 sponge block, and lanes one permutation's
/// output hands out.
const P1_RATE: usize = super::p1w16_emit::RATE_FELTS;
const P1_OUT: usize = 16;

impl SpongeSchedule {
    pub fn new(entry: SpongeEntry) -> Self {
        Self {
            buffered: entry.buffered_felts,
            out_pos: entry.out_pos,
            hashes: Vec::new(),
            p1: entry.p1.map(|p| (p, 0)),
            bytes: entry.bytes.map(|t| (t, 0)),
        }
    }

    /// `append_bytes` / `append_field_element`: the buffer grows and any
    /// buffered squeeze output is dropped (`:205-210`). Under Poseidon1, each
    /// felt is a lane: a full rate permutes (`Transcript::put1`).
    pub fn absorb(&mut self, felts: usize) {
        if let Some((t, _)) = &mut self.bytes {
            // A felt is its eight big-endian bytes.
            t.segment += BYTES_PER_FELT * felts;
            t.out_pos = CANDIDATES_PER_SQUEEZE;
            return;
        }
        if let Some((p, perms)) = &mut self.p1 {
            for _ in 0..felts {
                p.pending += 1;
                p.unread = 0;
                if p.pending == P1_RATE {
                    *perms += 1;
                    p.pending = 0;
                    p.unread = P1_OUT;
                }
            }
            return;
        }
        self.buffered += felts;
        self.out_pos = CANDIDATES_PER_SQUEEZE;
    }

    /// `append_bytes(root, 32)`: four felts, and under Poseidon1 the length
    /// before them.
    pub fn absorb_root(&mut self) {
        let len = usize::from(self.p1.is_some());
        // Under BLAKE3 the 32 bytes are four felts' worth: the same count.
        self.absorb(len + DIGEST_FELTS);
    }

    /// `sample()`: the buffer is hashed, and the digest is re-absorbed — which
    /// is why the buffer is FOUR felts afterwards and not none (`:104-110`).
    pub fn squeeze(&mut self) {
        if let Some((t, compressions)) = &mut self.bytes {
            *compressions += byte_hash_compressions(t.segment);
            t.segment = SQUEEZE_BYTES;
            t.out_pos = 0;
            return;
        }
        self.hashes.push(SpongeHash::Squeeze(self.buffered));
        self.buffered = DIGEST_FELTS;
        self.out_pos = 0;
    }

    /// `next_sample_u64`: refill only when nothing is in hand.
    pub fn candidate(&mut self) {
        if let Some((t, _)) = &self.bytes {
            if t.out_pos >= CANDIDATES_PER_SQUEEZE {
                self.squeeze();
            }
            if let Some((t, _)) = &mut self.bytes {
                t.out_pos += 1;
            }
            return;
        }
        if let Some((p, perms)) = &mut self.p1 {
            if p.unread == 0 {
                *perms += 1;
                p.pending = 0;
                p.unread = P1_OUT;
            }
            p.unread -= 1;
            return;
        }
        if self.out_pos >= CANDIDATES_PER_SQUEEZE {
            self.squeeze();
        }
        self.out_pos += 1;
    }

    /// `sample_field_element` on the cubic extension: one candidate a
    /// coordinate, no rejection (`CANDIDATES_PER_COORDINATE = Some(1)`).
    pub fn draw_ext(&mut self) {
        // Two candidates a coordinate under BLAKE3, drawn whichever lands.
        let per = if self.bytes.is_some() {
            BYTE_CANDIDATES_PER_COORDINATE
        } else {
            1
        };
        for _ in 0..COORDINATES_PER_EXT * per {
            self.candidate();
        }
    }

    /// `check_grind`: at zero bits it returns before reading the state and
    /// before absorbing the nonce (`whir_chain.rs:131-133`), so it is not in the
    /// schedule at all. Otherwise `state()` over the buffer, then the nonce's
    /// eight big-endian bytes.
    pub fn grind(&mut self, bits: usize) {
        if bits == 0 {
            return;
        }
        if let Some((t, compressions)) = &mut self.bytes {
            // `state()` over the segment, then the nonce's eight bytes. The
            // nonce check's own two compressions are the chain's grind term
            // (`whir_chain::chain_grind_perms`), as on the RPX arm.
            *compressions += byte_hash_compressions(t.segment);
            self.absorb(NONCE_FELTS);
            return;
        }
        if let Some((p, perms)) = &mut self.p1 {
            // `state()` flushes a COPY: one permutation when lanes are pending,
            // none adopted. Then the nonce's `append_bytes`, length and felt.
            if p.pending > 0 {
                *perms += 1;
            }
            self.absorb(1 + NONCE_FELTS);
            return;
        }
        self.hashes.push(SpongeHash::State(self.buffered));
        self.absorb(NONCE_FELTS);
    }
}

/// Felts the grind's nonce occupies: `nonce.to_be_bytes()` is eight.
const NONCE_FELTS: usize = 1;

impl SpongeSchedule {
    /// `state()`: the buffer hashed, and left alone ([`WhirTranscript::state_digest`]).
    pub fn state(&mut self) {
        if let Some((t, compressions)) = &mut self.bytes {
            *compressions += byte_hash_compressions(t.segment);
            return;
        }
        if let Some((p, perms)) = &mut self.p1 {
            if p.pending > 0 {
                *perms += 1;
            }
            return;
        }
        self.hashes.push(SpongeHash::State(self.buffered));
    }
}

impl SpongeSchedule {
    /// The hashes performed, in order — what a leg's schedule half is summed
    /// from.
    pub fn hashes(&self) -> &[SpongeHash] {
        &self.hashes
    }

    /// Where the sponge is left, so one leg's schedule can be continued by the
    /// next in the same program.
    pub fn entry(&self) -> SpongeEntry {
        SpongeEntry {
            buffered_felts: self.buffered,
            out_pos: self.out_pos,
            p1: self.p1.map(|(p, _)| p),
            bytes: self.bytes.map(|(t, _)| t),
        }
    }

    /// INSTRUCTIONS the hashes cost. Under Poseidon1 an estimate, four a
    /// permutation (its rate words and the `Hash16` row): the census reads the
    /// emitted program for the exact count.
    pub fn rows(&self) -> usize {
        if let Some((_, perms)) = self.p1 {
            return 4 * perms;
        }
        if let Some((_, compressions)) = self.bytes {
            // An estimate, as Poseidon1's: a compression's four message
            // `Pack`s and its row (the felts' `BitDec`s are not in it); the
            // census reads the emitted program.
            return 5 * compressions;
        }
        self.hashes.iter().map(|hash| hash.rows()).sum()
    }

    /// PERMUTATIONS the hashes cost: under Poseidon1, `Hash16` rows.
    pub fn perms(&self) -> usize {
        if let Some((_, perms)) = self.p1 {
            return perms;
        }
        if let Some((_, compressions)) = self.bytes {
            return compressions;
        }
        self.hashes.iter().map(|hash| hash.perms()).sum()
    }
}

/// The cubic extension element a squeeze's lanes would produce, for tests that
/// need the host's value beside the machine's.
pub fn ext_from_lanes(a0: FE, a1: FE, a2: FE) -> FEE {
    FEE::new([a0, a1, a2])
}

/// Reuse [`super::epoch::emit_grinding_check`] for RPX's transcript digest. The host hashes
/// `PREFIX ‖ seed ‖ factor` and then `inner ‖ nonce_be`. The inner digest is already the outer
/// input's first rate cell. Check the top `bits` bits of the canonical first outer lane.
pub fn emit_grind_check(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    bits: u8,
    nonce: Felt,
) {
    if bits == 0 {
        return;
    }
    let seed = transcript.state_digest(b);
    super::epoch::emit_grinding_check(b, seed, nonce, bits);
    // `append_bytes(&nonce.to_be_bytes())`: eight big-endian bytes are one felt.
    transcript.absorb_nonce(b, nonce);
}

/// Beyond the state hash, grinding costs `8 + 2·bits` instructions. The inner digest is reused as a
/// cell without unpacking it.
pub const fn grind_check_rows(bits: usize) -> usize {
    if bits == 0 {
        return 0;
    }
    let seed_unpack = 1;
    let inner = 2 + 1;
    let outer = 1 + 1;
    let digest_unpack = 1;
    let range = 1 + 2 * bits;
    seed_unpack + inner + outer + digest_unpack + range
}

/// Count the prefix and factor constants for one grind. For a program pool, union the values across
/// distinct bit counts. Repeated grinds share these and their capacity words.
pub const fn grind_check_const_felts() -> usize {
    2
}
