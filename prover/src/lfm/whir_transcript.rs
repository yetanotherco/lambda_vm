//! Replay the WHIR Fiat–Shamir transcript inside the machine. The emitter tracks absorbs and output
//! cursors so the program reproduces the host schedule.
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
#[derive(Clone)]
pub struct WhirTranscript {
    arm: Arm,
}

/// Which sponge the builder's hash replays.
#[derive(Clone)]
enum Arm {
    /// The Poseidon1 sponge, when the builder verifies a Poseidon1 base.
    P1(P1Arm),
    /// The byte sponge (`TranscriptReplay`), when the builder verifies a
    /// 7-round BLAKE3 base (the module doc's "The BLAKE3 arm"). A Keccak
    /// builder takes the same arm under its own byte hash.
    Bytes(TranscriptReplay),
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
    /// Start the configured WHIR transcript. Poseidon1 and BLAKE3 start empty, matching their host
    /// `WhirHash::sponge` implementations (`DefaultTranscript::new(&[])` on the byte arm).
    pub fn for_builder(b: &mut LfmBuilder) -> Self {
        let arm = match b.wrap_hash() {
            WrapHash::Poseidon1 => Arm::P1(P1Arm {
                sponge: P1SpongeVar::new(b),
                consts: Vec::new(),
            }),
            WrapHash::Blake3 | WrapHash::Keccak => Arm::Bytes(TranscriptReplay::new(&[])),
        };
        Self { arm }
    }

    /// Whether this transcript replays the BLAKE3 byte sponge.
    pub fn is_bytes(&self) -> bool {
        matches!(self.arm, Arm::Bytes(_))
    }

    /// Append a constant byte run. Poseidon1 prefixes its length for this call, while BLAKE3
    /// appends the raw bytes.
    pub fn absorb_const_bytes(&mut self, bytes: &[u8]) {
        match &mut self.arm {
            Arm::P1(arm) => {
                arm.consts.push(FE::from(bytes.len() as u64));
                arm.consts.extend(const_byte_felts(bytes));
            }
            Arm::Bytes(t) => t.append_const_bytes(bytes),
        }
    }

    /// Absorb runtime felts. Poseidon1 absorbs field lanes without a length; BLAKE3 streams eight
    /// big-endian bytes per felt.
    pub fn absorb_felts(&mut self, b: &mut LfmBuilder, felts: &[Felt]) {
        match &mut self.arm {
            Arm::P1(arm) => {
                let sponge = arm.ready(b);
                for felt in felts {
                    sponge.put_felt(b, *felt);
                }
            }
            Arm::Bytes(t) => {
                for felt in felts {
                    let halves = super::transcript_replay::felt_be_halves(b, *felt);
                    append_runtime_halves(t, &halves);
                }
            }
        }
    }

    /// `append_field_element` of a cubic extension element: its three
    /// coordinates, big-endian and in order, are three felts of the stream.
    pub fn absorb_ext(&mut self, b: &mut LfmBuilder, value: Ext) {
        let lanes = b.unpack(value.as_cell());
        self.absorb_felts(b, &lanes[..COORDINATES_PER_EXT]);
    }

    /// `append_bytes(root, 32)` of a one-cell commitment: four canonical felts,
    /// big-endian (`digest_to_commitment`).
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

    /// Absorb one 32-byte root. Poseidon1 uses four big-endian felts and BLAKE3 uses eight
    /// little-endian halves.
    pub fn absorb_digest_lanes(&mut self, b: &mut LfmBuilder, lanes: &[[Felt; 4]]) {
        if let Arm::Bytes(t) = &mut self.arm {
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
            "a Poseidon1 digest is one cell of four felts"
        );
        self.absorb_byte_felts(b, DIGEST_FELTS * BYTES_PER_FELT, &lanes[0]);
    }

    /// `append_bytes(&nonce.to_be_bytes())`: eight big-endian bytes, one felt.
    pub fn absorb_nonce(&mut self, b: &mut LfmBuilder, nonce: Felt) {
        self.absorb_byte_felts(b, BYTES_PER_FELT, &[nonce]);
    }

    /// One `append_bytes` of the canonical big-endian bytes of `felts`, eight
    /// a felt (a W-LFM statement's public word is four): under Poseidon1 the
    /// length then the felts, under BLAKE3 the bytes.
    pub fn absorb_be_felts(&mut self, b: &mut LfmBuilder, felts: &[Felt]) {
        self.absorb_byte_felts(b, BYTES_PER_FELT * felts.len(), felts);
    }

    /// One `append_bytes` of `len` RUNTIME bytes that are exactly `felts`, big-
    /// endian: the felts on the byte arm, the length and then the felts under
    /// Poseidon1.
    fn absorb_byte_felts(&mut self, b: &mut LfmBuilder, len: usize, felts: &[Felt]) {
        if let Arm::P1(arm) = &mut self.arm {
            arm.consts.push(FE::from(len as u64));
        }
        self.absorb_felts(b, felts);
    }

    /// Four Poseidon1 candidates: the sponge squeezes lanes, not digests. BLAKE3 draws use
    /// [`Self::sample_ext`] and [`Self::sample_u64_pow2`].
    pub fn squeeze(&mut self, b: &mut LfmBuilder) -> [Felt; CANDIDATES_PER_SQUEEZE] {
        let sponge = self.p1_sponge(
            b,
            "a BLAKE3 squeeze is bytes, not four felts: draw through sample_ext / sample_u64_pow2",
        );
        core::array::from_fn(|_| sponge.squeeze(b))
    }

    /// `next_sample_u64` under Poseidon1: one squeezed lane.
    pub fn next_candidate(&mut self, b: &mut LfmBuilder) -> Felt {
        self.p1_sponge(
            b,
            "a BLAKE3 candidate is a 64-bit integer, not a felt: draw through sample_ext / \
             sample_u64_pow2",
        )
        .squeeze(b)
    }

    /// Draw three coordinates. Poseidon1 lanes are already canonical. BLAKE3 consumes two
    /// candidates per coordinate, and [`TranscriptReplay::sample_felt`] rejects only if both miss,
    /// where the host would draw again.
    pub fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
        if let Arm::Bytes(t) = &mut self.arm {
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
        if let Arm::Bytes(t) = &mut self.arm {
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
            !self.is_bytes(),
            "a BLAKE3 state is two words: read it with state_digest"
        );
        self.state_digest(b)[0]
    }

    /// `state()` in the builder's digest width: one cell under Poseidon1, two
    /// words of `u32` lanes under BLAKE3 (`Blake3Std` over the segment,
    /// unreversed: production finalizes a clone, with no reversal).
    pub fn state_digest(&mut self, b: &mut LfmBuilder) -> WrapDigest {
        match &mut self.arm {
            Arm::Bytes(t) => t.state(b),
            Arm::P1(arm) => WrapDigest::from_cell(arm.ready(b).digest(b)),
        }
    }

    /// Whether a runtime absorb here starts on a 4-byte boundary of the
    /// BLAKE3 segment, where its halves go in as they stand: off one, each is
    /// spliced byte by byte ([`append_runtime_halves`]). Always under
    /// Poseidon1, which takes whole felts.
    pub fn on_word_boundary(&self) -> bool {
        match &self.arm {
            Arm::Bytes(t) => t.segment_len().is_multiple_of(4),
            Arm::P1(_) => true,
        }
    }

    /// The Poseidon1 sponge, its pending constants put; `refusal` names the
    /// byte arm's draw to use instead.
    fn p1_sponge(&mut self, b: &mut LfmBuilder, refusal: &str) -> &mut P1SpongeVar {
        match &mut self.arm {
            Arm::P1(arm) => arm.ready(b),
            Arm::Bytes(_) => panic!("{refusal}"),
        }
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

/// Constant bytes as Poseidon1's `append_bytes` reads them: 8-byte BIG-endian
/// groups, the trailing partial group zero-extended on the LOW side (the
/// available bytes sit at the FRONT of a zeroed eight-byte buffer).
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
pub enum SpongeEntry {
    /// The Poseidon1 sponge's state, when the program verifies a Poseidon1
    /// base.
    P1(P1SpongeEntry),
    /// The byte sponge's state, when the program verifies a 7-round BLAKE3
    /// base.
    Bytes(ByteSpongeEntry),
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
    /// The empty transcript of a program built under `hash`: the empty
    /// Poseidon1 sponge (nothing pending, nothing to read), or the empty byte
    /// sponge (`DefaultTranscript::new(&[])`: no bytes, no squeeze in hand). A
    /// Keccak program takes the byte arm, as [`WhirTranscript::for_builder`]
    /// does.
    pub const fn fresh_for(hash: WrapHash) -> Self {
        match hash {
            WrapHash::Poseidon1 => Self::P1(P1SpongeEntry {
                pending: 0,
                unread: 0,
            }),
            WrapHash::Blake3 | WrapHash::Keccak => Self::Bytes(ByteSpongeEntry {
                segment: 0,
                out_pos: CANDIDATES_PER_SQUEEZE,
            }),
        }
    }
}

/// The sponge as the SCHEDULE sees it: what it holds and what it has in hand,
/// and the permutations (Poseidon1) or compressions (BLAKE3) it has spent.
///
/// Emits nothing. Every transition is one of the host's
/// (`default_transcript.rs`), named after it.
pub struct SpongeSchedule {
    state: SpongeEntry,
    spent: usize,
}

/// Lanes of rate in a Poseidon1 sponge block, and lanes one permutation's
/// output hands out.
const P1_RATE: usize = super::p1w16_emit::RATE_FELTS;
const P1_OUT: usize = 16;

impl SpongeSchedule {
    pub fn new(entry: SpongeEntry) -> Self {
        Self {
            state: entry,
            spent: 0,
        }
    }

    /// `append_bytes` / `append_field_element`: the buffer grows and any
    /// buffered squeeze output is dropped (`:205-210`). Under Poseidon1, each
    /// felt is a lane: a full rate permutes (`Transcript::put1`).
    pub fn absorb(&mut self, felts: usize) {
        match &mut self.state {
            SpongeEntry::Bytes(t) => {
                // A felt is its eight big-endian bytes.
                t.segment += BYTES_PER_FELT * felts;
                t.out_pos = CANDIDATES_PER_SQUEEZE;
            }
            SpongeEntry::P1(p) => {
                for _ in 0..felts {
                    p.pending += 1;
                    p.unread = 0;
                    if p.pending == P1_RATE {
                        self.spent += 1;
                        p.pending = 0;
                        p.unread = P1_OUT;
                    }
                }
            }
        }
    }

    /// `append_bytes(root, 32)`: four felts, and under Poseidon1 the length
    /// before them.
    pub fn absorb_root(&mut self) {
        let len = usize::from(matches!(self.state, SpongeEntry::P1(_)));
        // Under BLAKE3 the 32 bytes are four felts' worth: the same count.
        self.absorb(len + DIGEST_FELTS);
    }

    /// `next_sample_u64`: refill only when nothing is in hand.
    pub fn candidate(&mut self) {
        match &mut self.state {
            SpongeEntry::Bytes(t) => {
                if t.out_pos >= CANDIDATES_PER_SQUEEZE {
                    // `sample()`: the segment is hashed, and the reversed
                    // digest is all of the next one.
                    self.spent += byte_hash_compressions(t.segment);
                    t.segment = SQUEEZE_BYTES;
                    t.out_pos = 0;
                }
                t.out_pos += 1;
            }
            SpongeEntry::P1(p) => {
                if p.unread == 0 {
                    self.spent += 1;
                    p.pending = 0;
                    p.unread = P1_OUT;
                }
                p.unread -= 1;
            }
        }
    }

    /// `sample_field_element` on the cubic extension: one candidate a
    /// coordinate under Poseidon1, two under BLAKE3 (drawn whichever lands).
    pub fn draw_ext(&mut self) {
        let per = match self.state {
            SpongeEntry::Bytes(_) => BYTE_CANDIDATES_PER_COORDINATE,
            SpongeEntry::P1(_) => 1,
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
        self.state();
        match self.state {
            // The nonce's eight bytes. The nonce check's own two compressions
            // are the chain's grind term (`whir_chain::chain_grind_perms`).
            SpongeEntry::Bytes(_) => self.absorb(NONCE_FELTS),
            // The nonce's `append_bytes`: length and felt.
            SpongeEntry::P1(_) => self.absorb(1 + NONCE_FELTS),
        }
    }

    /// `state()`: the buffer hashed, and left alone ([`WhirTranscript::state_digest`]).
    /// Under Poseidon1 `state()` flushes a COPY: one permutation when lanes
    /// are pending, none adopted.
    pub fn state(&mut self) {
        match self.state {
            SpongeEntry::Bytes(t) => self.spent += byte_hash_compressions(t.segment),
            SpongeEntry::P1(p) => {
                if p.pending > 0 {
                    self.spent += 1;
                }
            }
        }
    }

    /// Where the sponge is left, so one leg's schedule can be continued by the
    /// next in the same program.
    pub fn entry(&self) -> SpongeEntry {
        self.state
    }

    /// INSTRUCTIONS the hashes cost, an estimate: four a Poseidon1
    /// permutation (its rate words and the `Hash16` row), five a BLAKE3
    /// compression (its four message `Pack`s and its row; the felts'
    /// `BitDec`s are not in it). The census reads the emitted program for the
    /// exact count.
    pub fn rows(&self) -> usize {
        match self.state {
            SpongeEntry::P1(_) => 4 * self.spent,
            SpongeEntry::Bytes(_) => 5 * self.spent,
        }
    }

    /// PERMUTATIONS the hashes cost: under Poseidon1, `Hash16` rows; under
    /// BLAKE3, compressions.
    pub fn perms(&self) -> usize {
        self.spent
    }
}

/// Felts the grind's nonce occupies: `nonce.to_be_bytes()` is eight.
const NONCE_FELTS: usize = 1;

/// The cubic extension element a squeeze's lanes would produce, for tests that
/// need the host's value beside the machine's.
pub fn ext_from_lanes(a0: FE, a1: FE, a2: FE) -> FEE {
    FEE::new([a0, a1, a2])
}

/// Check the grinding nonce against the transcript's state with
/// [`super::epoch::emit_grinding_check`], then absorb the nonce as the host does.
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
