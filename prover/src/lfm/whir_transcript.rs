//! Replay the WHIR Fiat–Shamir transcript inside the machine. The emitter tracks absorbs and output
//! cursors so the program reproduces the host schedule.
//!
//! BLAKE3 follows `Blake3StdTranscriptHash` through [`TranscriptReplay`]. It reverses the squeeze
//! and consumes two candidates per coordinate. Stream canonical field values and nonces big-endian,
//! and stream byte digest lanes little-endian. The byte packer splices runtime halves at an
//! unaligned cursor.

use super::builder::{Bit, Ext, Felt, LfmBuilder};
use super::edsl::{WrapDigest, WrapHash};
use super::transcript_replay::TranscriptReplay;

/// Felts a squeeze hands out before it must refill — `SQUEEZE_LEN / 8` in the
/// host's bytes (`default_transcript.rs:19`).
pub const CANDIDATES_PER_SQUEEZE: usize = 4;

/// Coordinates in an extension element (3 on the cubic, 4 under the PoC
/// feature `ext4`), each streamed as one felt.
pub const COORDINATES_PER_EXT: usize = crate::tables::types::EXT_DEGREE;

/// Bytes one felt occupies in the sponge's stream.
const BYTES_PER_FELT: usize = 8;

/// The WHIR transcript, replayed: the byte sponge (`TranscriptReplay`) under
/// the builder's byte hash. A clone is a fork: the host's
/// `transcript.clone()`, as the block's per-group forks take it.
#[derive(Clone)]
pub struct WhirTranscript {
    t: TranscriptReplay,
}

impl WhirTranscript {
    /// The replay state's structure, into a K / C key ([`TranscriptReplay::kc_shape`]).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn kc_shape(&self, w: &mut super::kc_shape::KeyW) {
        self.t.kc_shape(w);
    }

    /// Whether the replay state holds a plan value its K / C key reduces to a length or a flag
    /// ([`TranscriptReplay::kc_holds_values`]).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn kc_holds_values(&self) -> bool {
        self.t.kc_holds_values()
    }

    /// Start the configured WHIR transcript empty, matching the host's
    /// `multilinear::whir_hash::whir_sponge` (`DefaultTranscript::new(&[])`).
    pub fn for_builder(_b: &mut LfmBuilder) -> Self {
        Self {
            t: TranscriptReplay::new(&[]),
        }
    }

    /// Route 2's front: the WHIR transcript resumed after the block statement from the front
    /// seed's cells ([`TranscriptReplay::seeded`]); the caller binds them.
    pub(crate) fn seeded(cells: super::route2_sponge::FrontSeedCells) -> Self {
        Self {
            t: TranscriptReplay::seeded(cells),
        }
    }

    /// [`Self::seeded`] with a test-only deviation of the sponge or the replay's seed rules.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn seeded_with(
        cells: super::route2_sponge::FrontSeedCells,
        sponge: super::route2_sponge::CursorMutation,
        rule: super::transcript_replay::SeedRule,
    ) -> Self {
        Self {
            t: TranscriptReplay::seeded_with(cells, sponge, rule),
        }
    }

    /// Append a constant byte run.
    #[cfg_attr(test, track_caller)]
    pub fn absorb_const_bytes(&mut self, bytes: &[u8]) {
        #[cfg(test)]
        super::builder::census_hook::lit_site(std::panic::Location::caller(), 2);
        self.t.append_const_bytes(bytes);
    }

    /// Absorb runtime felts: eight big-endian bytes per felt.
    pub fn absorb_felts(&mut self, b: &mut LfmBuilder, felts: &[Felt]) {
        for felt in felts {
            let halves = super::transcript_replay::felt_be_halves(b, *felt);
            append_runtime_halves(&mut self.t, &halves);
        }
    }

    /// `append_field_element` of an extension element: its
    /// [`COORDINATES_PER_EXT`] coordinates, big-endian and in order, are that
    /// many felts of the stream.
    pub fn absorb_ext(&mut self, b: &mut LfmBuilder, value: Ext) {
        let lanes = b.unpack(value.as_cell());
        self.absorb_felts(b, &lanes[..COORDINATES_PER_EXT]);
    }

    /// Route 2, B2: `append_field_element` of the first `count` of `values`, `count` a cell equal
    /// to one of `reachable` (distinct counts), as one bounded tail of the segment
    /// ([`TranscriptReplay::append_bounded_halves`] over `24·count` bytes). The tail ends the
    /// segment: the next operation draws or reads the state. A value past the count that shares
    /// the final block with live bytes must be zero (the circuit refuses it otherwise); the caller
    /// binds `count`.
    pub fn absorb_exts_bounded(
        &mut self,
        b: &mut LfmBuilder,
        values: &[Ext],
        count: Felt,
        reachable: &[usize],
    ) {
        let mut halves = Vec::with_capacity(2 * COORDINATES_PER_EXT * values.len());
        for v in values {
            let lanes = b.unpack(v.as_cell());
            for c in &lanes[..COORDINATES_PER_EXT] {
                halves.extend(super::transcript_replay::felt_be_halves(b, *c));
            }
        }
        let per = BYTES_PER_FELT * COORDINATES_PER_EXT;
        let per_cell = b.felt_const(crate::tables::types::FE::from(per as u64));
        let len = b.mul(count, per_cell);
        let bytes: Vec<usize> = reachable.iter().map(|c| per * c).collect();
        self.t.append_bounded_halves(&halves, len, &bytes);
    }

    /// Route 2, the front at data shape: absorb the first `len` bytes of `halves` (four a half,
    /// the stream's bytes little-endian in each), `len` a cell equal to one of `reachable`, as one
    /// bounded tail of the segment ([`TranscriptReplay::append_bounded_halves`]). The tail ends
    /// the segment; the caller binds `len`.
    pub(crate) fn absorb_halves_bounded(
        &mut self,
        halves: &[Felt],
        len: Felt,
        reachable: &[usize],
    ) {
        self.t.append_bounded_halves(halves, len, reachable);
    }

    /// Route-2 cost lever B: `append_field_element` of the first `short` or `long` of `values`,
    /// the long count iff the boolean cell `long_bit` is one (the caller binds it), as one tail of
    /// the segment ([`TranscriptReplay::append_two_case_halves`]). The tail ends the segment.
    ///
    /// The values past the short count are not hashed when `long_bit = 0`; they are dead data,
    /// and dead data is canonical zeros (the route-2 rule): `(1 − long_bit)·v = 0` is asserted for
    /// each (two `LFM_XALU` rows a value), so a witness with junk there has no execution.
    pub(crate) fn absorb_exts_two_case(
        &mut self,
        b: &mut LfmBuilder,
        values: &[Ext],
        long_bit: Felt,
        short: usize,
        long: usize,
        mutation: super::route2_sponge::TwoCaseMutation,
    ) {
        assert!(
            short < long && long <= values.len(),
            "two counts within the values"
        );
        if !mutation.drops_dead_zero() {
            let one = b.felt_const(crate::tables::types::FE::one());
            let zero_e = b.ext_const(&crate::tables::types::FEE::zero());
            let short_bit =
                if mutation == super::route2_sponge::TwoCaseMutation::DeadZeroUsesWrongDegree {
                    long_bit
                } else {
                    b.sub(one, long_bit)
                };
            for v in &values[short..long] {
                let gated = b.emul_base(*v, short_bit);
                let _ = b.ediv(gated, zero_e);
            }
        }
        let mut halves = Vec::with_capacity(2 * COORDINATES_PER_EXT * long);
        for v in &values[..long] {
            let lanes = b.unpack(v.as_cell());
            for c in &lanes[..COORDINATES_PER_EXT] {
                halves.extend(super::transcript_replay::felt_be_halves(b, *c));
            }
        }
        let per = BYTES_PER_FELT * COORDINATES_PER_EXT;
        self.t
            .append_two_case_halves(&halves, long_bit, per * short, per * long, mutation);
    }

    /// Route 2, B2c: `append_field_element` of every value in `values` if `present` (a boolean
    /// cell the caller binds), else nothing ([`TranscriptReplay::append_halves_if`]).
    pub fn absorb_exts_if(&mut self, b: &mut LfmBuilder, present: Felt, values: &[Ext]) {
        let mut halves = Vec::with_capacity(2 * COORDINATES_PER_EXT * values.len());
        for v in values {
            let lanes = b.unpack(v.as_cell());
            for c in &lanes[..COORDINATES_PER_EXT] {
                halves.extend(super::transcript_replay::felt_be_halves(b, *c));
            }
        }
        self.t.append_halves_if(present, &halves);
    }

    /// `append_bytes(root, 32)` of a commitment: two words of `u32` lanes.
    pub fn absorb_root(&mut self, b: &mut LfmBuilder, digest: WrapDigest) {
        let lanes: Vec<[Felt; 4]> = digest.iter().map(|cell| b.unpack(*cell)).collect();
        self.absorb_digest_lanes(b, &lanes);
    }

    /// Lane 134: [`Self::absorb_root`] if `present` (a boolean cell the caller binds), else
    /// nothing ([`TranscriptReplay::append_halves_if`]).
    pub(crate) fn absorb_root_if(&mut self, b: &mut LfmBuilder, present: Felt, digest: WrapDigest) {
        let lanes: Vec<[Felt; 4]> = digest.iter().map(|cell| b.unpack(*cell)).collect();
        assert_eq!(lanes.len(), super::edsl::NODE_WORDS, "a node");
        let mut halves: Vec<Felt> = lanes.iter().flatten().copied().collect();
        halves.truncate(super::edsl::NODE_HALVES);
        self.t.append_halves_if(present, &halves);
    }

    /// `append_bytes(&own.binding_state())` of a transcript's state (re-applies zf/sec160's
    /// 111054770 at the widened state): the whole node-width state, 32 bytes (eight halves) at
    /// 32-byte nodes and BLAKE2b-320's 40 (ten halves of three words) under `blake2b-320`, as the
    /// host's group fork appends it (`IsTranscript::binding_state`). The state comes from
    /// [`Self::state_digest_wide`].
    pub fn absorb_state(&mut self, b: &mut LfmBuilder, digest: WrapDigest) {
        let lanes: Vec<[Felt; 4]> = digest.iter().map(|cell| b.unpack(*cell)).collect();
        assert_eq!(
            lanes.len(),
            super::whir_block::STATE_WORDS,
            "a published transcript state is one node wide"
        );
        let mut halves: Vec<Felt> = lanes.iter().flatten().copied().collect();
        halves.truncate(super::edsl::NODE_HALVES);
        append_runtime_halves(&mut self.t, &halves);
    }

    /// Absorb one 32-byte root: eight little-endian halves.
    pub fn absorb_digest_lanes(&mut self, _b: &mut LfmBuilder, lanes: &[[Felt; 4]]) {
        assert_eq!(
            lanes.len(),
            super::edsl::NODE_WORDS,
            "a node is two words of u32 lanes (three under blake2b-320)"
        );
        let mut halves: Vec<Felt> = lanes.iter().flatten().copied().collect();
        halves.truncate(super::edsl::NODE_HALVES);
        append_runtime_halves(&mut self.t, &halves);
    }

    /// Runtime halves as they stand: each half a `u32` whose four little-endian bytes enter the
    /// stream (a small value's little-endian `u64` is `[v, 0]`). The caller bounds each half below
    /// `2^32`.
    pub(crate) fn absorb_runtime_halves(&mut self, halves: &[Felt]) {
        append_runtime_halves(&mut self.t, halves);
    }

    /// `append_bytes(&nonce.to_be_bytes())`: eight big-endian bytes, one felt.
    pub fn absorb_nonce(&mut self, b: &mut LfmBuilder, nonce: Felt) {
        self.absorb_felts(b, &[nonce]);
    }

    /// One `append_bytes` of the canonical big-endian bytes of `felts`, eight
    /// a felt (a W-LFM statement's public word is four).
    pub fn absorb_be_felts(&mut self, b: &mut LfmBuilder, felts: &[Felt]) {
        self.absorb_felts(b, felts);
    }

    /// Draw [`COORDINATES_PER_EXT`] coordinates: two candidates per coordinate, and
    /// [`TranscriptReplay::sample_felt`] rejects only if both miss, where the
    /// host would draw again.
    pub fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
        self.t.sample_ext(b)
    }

    /// Sample the low `nbits` for the Merkle walk. The power-of-two bound gives
    /// threshold zero; the requested bits are in the low `u32` half.
    pub fn sample_u64_pow2(&mut self, b: &mut LfmBuilder, nbits: usize) -> Vec<Bit> {
        self.t.sample_u64_pow2(b, nbits)
    }

    /// `state()` for grinding, without advancing the transcript: two words of
    /// `u32` lanes (`Blake3Std` over the segment, unreversed: production
    /// finalizes a clone, with no reversal).
    pub fn state_digest(&mut self, b: &mut LfmBuilder) -> WrapDigest {
        self.t.state(b)
    }

    /// The state a statement publishes, at the node width
    /// ([`TranscriptReplay::state_wide`]; `multilinear::whir_hash::sponge_state` on the host):
    /// three words under `blake2b-320`, [`Self::state_digest`] otherwise.
    pub fn state_digest_wide(&mut self, b: &mut LfmBuilder) -> WrapDigest {
        self.t.state_wide(b)
    }

    /// Every later field draw live under `live` ([`TranscriptReplay::set_live`]).
    pub(crate) fn set_live(&mut self, live: Option<Felt>) {
        self.t.set_live(live);
    }

    /// The post-squeeze state's eight halves ([`TranscriptReplay::squeezed_halves`]).
    pub fn squeezed_halves(&self) -> Option<Vec<Felt>> {
        self.t.squeezed_halves()
    }

    /// The post-squeeze state over `halves`; the next operation must absorb
    /// ([`TranscriptReplay::from_squeezed_halves`]).
    pub fn from_squeezed_halves(halves: Vec<Felt>) -> Self {
        Self {
            t: TranscriptReplay::from_squeezed_halves(halves),
        }
    }

    /// The full post-squeeze replay state ([`TranscriptReplay::squeezed_state`]).
    pub fn squeezed_state(&self) -> Option<super::transcript_replay::SqueezedState> {
        self.t.squeezed_state()
    }

    /// Resume at a post-squeeze state, buffer and cursor included
    /// ([`TranscriptReplay::from_squeezed_state`]).
    pub fn from_squeezed_state(state: super::transcript_replay::SqueezedState) -> Self {
        Self {
            t: TranscriptReplay::from_squeezed_state(state),
        }
    }

    /// The whole state just after a draw ([`TranscriptReplay::drawn_state`]).
    pub(crate) fn drawn_state(&self) -> Option<super::transcript_replay::DrawnState> {
        self.t.drawn_state()
    }

    /// Resume at a state just after a draw ([`TranscriptReplay::from_drawn_state`]).
    pub(crate) fn from_drawn_state(state: super::transcript_replay::DrawnState) -> Self {
        Self {
            t: TranscriptReplay::from_drawn_state(state),
        }
    }

    /// Whether a runtime absorb here starts on a 4-byte boundary of the
    /// BLAKE3 segment, where its halves go in as they stand: off one, each is
    /// spliced byte by byte ([`append_runtime_halves`]).
    pub fn on_word_boundary(&self) -> bool {
        self.t.segment_len().is_multiple_of(4)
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

/// INSTRUCTIONS an absorbed extension element or commitment emits: the one
/// `Unpack` that turns the cell into lanes.
pub const fn absorb_unpack_rows() -> usize {
    1
}

/// INSTRUCTIONS `sample_ext` emits beyond its squeezes: one `Pack`.
pub const fn sample_ext_rows() -> usize {
    1
}

/// Felts a root occupies when it is absorbed: 32 bytes (40 under `blake2b-320`).
pub const DIGEST_FELTS: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES / 8;

/// Start the cost schedule from the caller's transcript state. A nested verifier inherits the
/// statement and earlier tables' absorbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpongeEntry {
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

/// Bytes a squeeze re-absorbs: its 32 reversed digest bytes (after the carried 8 under
/// `blake2b-320`: `Blake2b320Sponge`).
const SQUEEZE_BYTES: usize = if cfg!(feature = "blake2b-320") {
    40
} else {
    32
};

/// 64-bit candidates one BLAKE3 coordinate draws
/// (`Blake3StdTranscriptHash::CANDIDATES_PER_COORDINATE`).
const BYTE_CANDIDATES_PER_COORDINATE: usize = 2;

/// BLAKE3 compressions a `Blake3Std` hash of `len` bytes costs: one a 64-byte
/// block, and one for the empty message (`chain::num_blocks`).
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
const fn byte_hash_compressions(len: usize) -> usize {
    crypto::hash::blake3::chain::num_blocks(len)
}

/// BLAKE2b compressions a byte hash of `len` bytes costs under a BLAKE2b
/// hash: one a 128-byte block, and one for the empty message.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
const fn byte_hash_compressions(len: usize) -> usize {
    let n = len.div_ceil(super::blake2b_lean::BLOCK_BYTES);
    if n == 0 { 1 } else { n }
}

impl SpongeEntry {
    /// The empty transcript of a program built under `hash`: the empty byte
    /// sponge (`DefaultTranscript::new(&[])`: no bytes, no squeeze in hand).
    pub const fn fresh_for(hash: WrapHash) -> Self {
        match hash {
            WrapHash::Blake3 => Self::Bytes(ByteSpongeEntry {
                segment: 0,
                out_pos: CANDIDATES_PER_SQUEEZE,
            }),
        }
    }
}

/// The sponge as the SCHEDULE sees it: what it holds and what it has in hand,
/// and the compressions it has spent.
///
/// Emits nothing. Every transition is one of the host's
/// (`default_transcript.rs`), named after it.
#[derive(Clone)]
pub struct SpongeSchedule {
    state: SpongeEntry,
    spent: usize,
}

impl SpongeSchedule {
    /// Compressions spent so far.
    pub(crate) fn spent(&self) -> usize {
        self.spent
    }

    /// Charge `n` more compressions spent on a branch whose state is discarded (route 2's dead
    /// slots, run from a copy of this state).
    pub(crate) fn charge(&mut self, n: usize) {
        self.spent += n;
    }
}

impl SpongeSchedule {
    pub fn new(entry: SpongeEntry) -> Self {
        Self {
            state: entry,
            spent: 0,
        }
    }

    /// `append_bytes` / `append_field_element`: the buffer grows and any
    /// buffered squeeze output is dropped (`:205-210`).
    pub fn absorb(&mut self, felts: usize) {
        let SpongeEntry::Bytes(t) = &mut self.state;
        // A felt is its eight big-endian bytes.
        t.segment += BYTES_PER_FELT * felts;
        t.out_pos = CANDIDATES_PER_SQUEEZE;
    }

    /// `append_bytes(root, 32)`: the 32 bytes are four felts' worth.
    pub fn absorb_root(&mut self) {
        self.absorb(DIGEST_FELTS);
    }

    /// `next_sample_u64`: refill only when nothing is in hand.
    pub fn candidate(&mut self) {
        let SpongeEntry::Bytes(t) = &mut self.state;
        if t.out_pos >= CANDIDATES_PER_SQUEEZE {
            // `sample()`: the segment is hashed, and the reversed digest is
            // all of the next one.
            self.spent += byte_hash_compressions(t.segment);
            t.segment = SQUEEZE_BYTES;
            t.out_pos = 0;
        }
        t.out_pos += 1;
    }

    /// `sample_field_element` on the extension: two candidates a coordinate
    /// (drawn whichever lands), so 6 on the cubic and 8 (two whole squeezes)
    /// under `ext4`.
    pub fn draw_ext(&mut self) {
        for _ in 0..COORDINATES_PER_EXT * BYTE_CANDIDATES_PER_COORDINATE {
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
        // The nonce's eight bytes. The nonce check's own two compressions are
        // the chain's grind term (`whir_chain::chain_grind_perms`).
        self.absorb(NONCE_FELTS);
    }

    /// `state()`: the buffer hashed, and left alone ([`WhirTranscript::state_digest`]).
    pub fn state(&mut self) {
        let SpongeEntry::Bytes(t) = self.state;
        self.spent += byte_hash_compressions(t.segment);
    }

    /// Where the sponge is left, so one leg's schedule can be continued by the
    /// next in the same program.
    pub fn entry(&self) -> SpongeEntry {
        self.state
    }

    /// INSTRUCTIONS the hashes cost, an estimate: five a BLAKE3 compression
    /// (its four message `Pack`s and its row; the felts' `BitDec`s are not in
    /// it). The census reads the emitted program for the exact count.
    pub fn rows(&self) -> usize {
        5 * self.spent
    }

    /// The BLAKE3 compressions the hashes cost.
    pub fn perms(&self) -> usize {
        self.spent
    }
}

/// A body's transcript ([`kc_body::tr::Transcript`]) is the WHIR transcript as it stands (fresh,
/// forked or live): each operation forwards.
impl kc_body::tr::Transcript<LfmBuilder> for WhirTranscript {
    #[cfg_attr(test, track_caller)]
    fn absorb_const_bytes(&mut self, _b: &mut LfmBuilder, bytes: &[u8]) {
        WhirTranscript::absorb_const_bytes(self, bytes)
    }
    fn absorb_ext(&mut self, b: &mut LfmBuilder, value: Ext) {
        WhirTranscript::absorb_ext(self, b, value)
    }
    fn absorb_digest_lanes(&mut self, b: &mut LfmBuilder, lanes: &[[Felt; 4]]) {
        WhirTranscript::absorb_digest_lanes(self, b, lanes)
    }
    fn absorb_root(&mut self, b: &mut LfmBuilder, root: &WrapDigest) {
        WhirTranscript::absorb_root(self, b, *root)
    }
    fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
        WhirTranscript::sample_ext(self, b)
    }
    fn sample_index(&mut self, b: &mut LfmBuilder, nbits: usize) -> Vec<Bit> {
        self.sample_u64_pow2(b, nbits)
    }
    fn grind(&mut self, b: &mut LfmBuilder, bits: u8, nonce: Felt) {
        emit_grind_check(b, self, bits, nonce)
    }
    fn state_digest_wide(&mut self, b: &mut LfmBuilder) -> WrapDigest {
        WhirTranscript::state_digest_wide(self, b)
    }
    fn absorb_state(&mut self, b: &mut LfmBuilder, state: &WrapDigest) {
        WhirTranscript::absorb_state(self, b, *state)
    }
    type State = super::transcript_replay::DrawnState;
    fn squeezed(&self) -> Self::State {
        self.drawn_state()
            .expect("the transcript stands just after a draw")
    }
    fn resumed(state: Self::State) -> Self {
        WhirTranscript::from_drawn_state(state)
    }
    fn mux_state(
        b: &mut LfmBuilder,
        bit: Bit,
        old: &Self::State,
        new: &Self::State,
    ) -> Self::State {
        assert!(
            old.lanes.is_none() && new.lanes.is_none(),
            "a state is selected with no half-read word"
        );
        super::transcript_replay::DrawnState {
            state: super::route2_counts::mux_squeezed_state(b, bit, &old.state, &new.state),
            lanes: None,
        }
    }
}

/// Felts the grind's nonce occupies: `nonce.to_be_bytes()` is eight.
const NONCE_FELTS: usize = 1;

/// Check the grinding nonce against the transcript's state with
/// [`super::epoch::emit_grinding_check`], then absorb the nonce as the host does.
pub fn emit_grind_check(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    bits: u8,
    nonce: Felt,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_grind_check");
    emit_grind_check_live(b, transcript, bits, nonce, None)
}

/// [`emit_grind_check`] under a liveness cell ([`super::epoch::emit_grinding_check_live`]).
pub(crate) fn emit_grind_check_live(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    bits: u8,
    nonce: Felt,
    live: Option<Felt>,
) {
    if bits == 0 {
        return;
    }
    let seed = transcript.state_digest(b);
    super::epoch::emit_grinding_check_live(b, seed, nonce, bits, live);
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
