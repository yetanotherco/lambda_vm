//! Replay the host transcript in LFM. The emitter fixes absorb order, squeeze positions and refills
//! in the program. The machine computes the values.
//!
//! The byte sampler reads candidate `i` from lane `3 − i` of the plain digest. The digest reversal
//! and big-endian candidate read cancel. Keep the reversed digest for reabsorption and
//! [`TranscriptReplay::sample`]. Each candidate stays in two halves until [`assert_canonical`]
//! enforces the Goldilocks bound.
//!
//! Byte packing happens per segment, so adjacent constants share a cursor. Algebraic appends
//! preserve host call boundaries because each call prefixes its own length.
//!
//! The program fixes candidate consumption. If all candidates for a coordinate miss, the host
//! redraws and the machine has no witness. Algebraic squeezes produce canonical felts directly.

use crate::tables::types::FE;

use super::algebraic_transcript::AlgebraicTranscript;
use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::edsl::{self, ByteWrapHash, SpongeVar, WrapHash};
use super::keccak_host::{BYTES_PER_HALF, SQUEEZE_LEN};
use super::layout::keccak::DIGEST_WORDS;

/// `u32` halves in one 32-byte squeeze.
const SQUEEZE_HALVES: usize = SQUEEZE_LEN / BYTES_PER_HALF;

/// Bytes in one 64-bit candidate.
const CANDIDATE_BYTES: usize = 8;

/// Candidates one squeeze yields.
const CANDIDATES_PER_SQUEEZE: usize = SQUEEZE_LEN / CANDIDATE_BYTES;

/// `2^32 − 1` — the only `hi` half that can put a candidate at or above `p`.
const HI_MAX: u64 = 0xFFFF_FFFF;

/// Preserve each host `append_bytes` call. The byte arm concatenates them, while the algebraic arm
/// prefixes each call with its own length. Merging calls changes the algebraic transcript.
#[derive(Clone)]
enum Append {
    /// Compile-time bytes, any length, any alignment.
    Const(Vec<u8>),
    /// `byte_len` machine-computed bytes carried as `ceil(byte_len / 4)` `u32`
    /// halves, four bytes each little-endian. The trailing half carries only
    /// its low `byte_len % 4` bytes.
    Bytes { halves: Vec<Felt>, byte_len: usize },
}

impl Append {
    /// The byte arm's view: appends flattened into packer pieces, boundaries
    /// discarded because the byte stream does not have them.
    fn push_pieces(&self, out: &mut Vec<SegPiece>) {
        match self {
            Append::Const(bytes) => out.push(SegPiece::Const(bytes.clone())),
            Append::Bytes { halves, byte_len } => {
                let full = byte_len / BYTES_PER_HALF;
                let rem = byte_len % BYTES_PER_HALF;
                if full > 0 {
                    out.push(SegPiece::Halves(halves[..full].to_vec()));
                }
                if rem > 0 {
                    out.push(SegPiece::Partial(halves[full], rem));
                }
            }
        }
    }
}

/// Pending segment data, packed together at squeeze time to preserve the byte cursor.
#[derive(Clone)]
enum SegPiece {
    /// Compile-time bytes. Consecutive runs of these are concatenated before
    /// being chunked into halves, so a constant of any length may sit anywhere.
    Const(Vec<u8>),
    /// Machine-computed `u32` halves, four bytes each little-endian. Opaque
    /// felts, so they must land on a 4-byte boundary of the segment.
    Halves(Vec<Felt>),
    /// A machine half carrying only its low `n` bytes (`n` in `1..4`) — the
    /// trailing piece of a byte string whose length is not a multiple of four.
    /// The packer masks it and pins the unused high bytes to zero.
    Partial(Felt, usize),
}

/// A 64-bit candidate as the two `u32` halves the machine actually holds:
/// `value = hi·2^32 + lo`.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub lo: Felt,
    pub hi: Felt,
}

/// Cache the plain digest's unpacks. The first two candidates read word 1 and the next two read
/// word 0.
#[derive(Clone)]
struct SqueezeBuf {
    // Carries its own width, so an algebraic squeeze (ONE cell) fits unchanged.
    words: edsl::WrapDigest,
    lanes: [Option<[Felt; 4]>; DIGEST_WORDS],
}

/// A clone implements the host's per-table fork. It copies pending constants and cell handles
/// without re-emitting the shared prefix.
#[derive(Clone)]
pub struct TranscriptReplay {
    /// The pending appends — the hasher's unfinalized input. Turned into halves
    /// (byte arm) or driven into the chain (algebraic arm) at the squeeze, never
    /// at the append.
    segment: Vec<Append>,
    /// The segment's length in BYTES: what drives keccak's length-dependent
    /// padding, and what decides where every half boundary falls.
    segment_len: usize,
    buf: Option<SqueezeBuf>,
    /// Bytes already handed out of the buffer; `SQUEEZE_LEN` means "empty, the
    /// next candidate forces a squeeze".
    out_pos: usize,
    /// Initialize the compress chain on the first builder-taking call. The builder selects the
    /// hash, including overrides for hash-pinned instruments.
    sponge: Option<SpongeVar>,
    /// ★ The POSEIDON1 arm's sponge (ZisK's transcript, `p1w16_emit`), lazily
    /// like [`Self::sponge`] and for the same reason. Every append drains into
    /// it in host order at the next builder-taking call.
    p1: Option<super::p1w16_emit::P1SpongeVar>,
}

impl TranscriptReplay {
    /// `DefaultTranscript::new(seed)` — an empty sponge with `seed` absorbed.
    ///
    /// The seed is a program constant, interned by the builder. Anything the
    /// machine COMPUTES is absorbed with [`TranscriptReplay::append_halves`].
    pub fn new(seed: &[u8]) -> Self {
        let mut t = Self {
            segment: Vec::new(),
            segment_len: 0,
            buf: None,
            out_pos: SQUEEZE_LEN,
            sponge: None,
            p1: None,
        };
        t.append_const_bytes(seed);
        t
    }

    /// Append four little-endian bytes per half at a four-byte cursor boundary. Use
    /// [`Self::append_halves_misaligned`] to splice across that boundary.
    pub fn append_halves(&mut self, halves: &[Felt]) {
        self.assert_appendable();
        self.segment.push(Append::Bytes {
            halves: halves.to_vec(),
            byte_len: BYTES_PER_HALF * halves.len(),
        });
        self.segment_len += BYTES_PER_HALF * halves.len();
        // Absorbing invalidates the buffer: a later challenge must depend on
        // this input, so bytes squeezed before it are dropped.
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Append a word of four `u32` halves. Byte-hash bus range checks reject full felts in these
    /// lanes.
    pub fn append_word(&mut self, b: &mut LfmBuilder, w: Cell) {
        let lanes = b.unpack(w);
        self.append_halves(&lanes);
    }

    /// Absorb one 32-byte commitment using the configured digest width. For an algebraic root, the
    /// host's canonical big-endian serialization and `bytes_to_cell` recover the original four
    /// felts. A noncanonical byte group would reduce, so use this shortcut only for the hash
    /// backend's digest cells.
    pub fn append_root_cells(&mut self, b: &mut LfmBuilder, cells: &[Cell]) {
        if Self::is_p1(b) {
            // `P1Transcript::append_bytes(root)`: the length 32, then the root's
            // 8-byte big-endian groups — its four digest lanes, by the node
            // encoding's cancellation (`digest_to_commitment`).
            assert_eq!(cells.len(), 1, "a Poseidon1 root is ONE cell");
            let mut sponge = self.drive_p1(b);
            sponge.put_const(b, FE::from(32u64));
            for lane in b.unpack(cells[0]) {
                sponge.put_felt(b, lane);
            }
            self.p1 = Some(sponge);
            return;
        }
        if Self::is_algebraic(b) {
            assert_eq!(cells.len(), 1, "an algebraic root is ONE cell");
            let mut sponge = self.drive_chain(b);
            // The prefix from the rule, applied at a 32-byte payload length.
            let rule = AlgebraicTranscript::append_bytes_cells(&[0u8; 32]);
            assert_eq!(rule.len(), 2, "32 bytes is one prefix and one cell");
            let prefix = b.digest_const(rule[0]);
            sponge.absorb(b, prefix.as_cell());
            sponge.absorb(b, cells[0]);
            self.sponge = Some(sponge);
            return;
        }
        let mut halves = Vec::with_capacity(4 * cells.len());
        for c in cells {
            halves.extend_from_slice(&b.unpack(*c));
        }
        self.append_halves(&halves);
    }

    /// [`Self::append_root_cells`] where the cursor is not 4-byte aligned — the
    /// statement leg's position. Identical on the algebraic arm, which has no
    /// cursor at all.
    pub fn append_root_cells_misaligned(&mut self, b: &mut LfmBuilder, cells: &[Cell]) {
        if Self::is_algebraic(b) || Self::is_p1(b) {
            self.append_root_cells(b, cells);
            return;
        }
        let mut halves = Vec::with_capacity(4 * cells.len());
        for c in cells {
            halves.extend_from_slice(&b.unpack(*c));
        }
        self.append_halves_misaligned(&halves);
    }

    /// Keep the digest in a single append. Splitting the words adds another length prefix on the
    /// algebraic arm.
    pub fn append_digest(&mut self, b: &mut LfmBuilder, words: &[Cell; DIGEST_WORDS]) {
        let mut halves = Vec::with_capacity(4 * DIGEST_WORDS);
        for w in words {
            halves.extend_from_slice(&b.unpack(*w));
        }
        self.append_halves(&halves);
    }

    /// Match the host's canonical eight-byte big-endian encoding. The byte path uses
    /// [`felt_be_halves`]. The algebraic path places the original felt in lane 0 of the
    /// length-tagged payload.
    pub fn append_felt(&mut self, b: &mut LfmBuilder, v: Felt) {
        if Self::is_p1(b) {
            // `append_bytes(&canonical(v).to_be_bytes())`: the length 8, then the
            // one 8-byte big-endian group, which is `v`.
            let mut sponge = self.drive_p1(b);
            sponge.put_const(b, FE::from(8u64));
            sponge.put_felt(b, v);
            self.p1 = Some(sponge);
            return;
        }
        if Self::is_algebraic(b) {
            let mut sponge = self.drive_chain(b);
            // The host's eight-byte grouping produces exactly one payload cell. Use a nonzero probe
            // to verify that the felt lands in lane 0.
            const PROBE: u64 = 0x0123_4567_89ab_cdef;
            let rule = AlgebraicTranscript::append_bytes_cells(&PROBE.to_be_bytes());
            assert_eq!(rule.len(), 2, "eight bytes is one prefix and one cell");
            assert_eq!(
                rule[1],
                [FE::from(PROBE), FE::zero(), FE::zero(), FE::zero()],
                "a felt's eight big-endian bytes must cellify to lane 0 alone"
            );
            let prefix = b.digest_const(rule[0]);
            sponge.absorb(b, prefix.as_cell());
            let zero = b.felt_const(FE::zero());
            let cell = b.pack_word([v, zero, zero, zero]);
            sponge.absorb(b, cell);
            self.sponge = Some(sponge);
            return;
        }
        let halves = felt_be_halves(b, v);
        self.append_halves(&halves);
    }

    /// Absorb the three coordinates in order 0, 1, 2 as one host call. Each streams eight
    /// big-endian bytes. Preserving the call keeps the algebraic length prefix correct.
    pub fn append_ext(&mut self, b: &mut LfmBuilder, coords: [Felt; 3]) {
        if Self::is_p1(b) {
            // `append_field_element`: the three coefficients, no length.
            let mut sponge = self.drive_p1(b);
            for c in coords {
                sponge.put_felt(b, c);
            }
            self.p1 = Some(sponge);
            return;
        }
        if Self::is_algebraic(b) {
            let mut sponge = self.drive_chain(b);
            // `field_element_cell`'s layout, in the machine's spelling: lanes
            // 0-2 the coordinates, lane 3 zero. `pack_ext` already IS that
            // packing, so the layout has one definition rather than two.
            let cell = b.pack_ext(coords[0], coords[1], coords[2]);
            sponge.absorb_felts(b, cell.as_cell());
            self.sponge = Some(sponge);
            return;
        }
        for c in coords {
            self.append_felt(b, c);
        }
    }

    /// Queue constant bytes at any cursor. On the byte arm pack the whole segment at squeeze time,
    /// so a constant tail can share a half with the next append. Use the misaligned append for
    /// runtime halves that straddle this boundary. Keep call boundaries for the algebraic arm.
    pub fn append_const_bytes(&mut self, bytes: &[u8]) {
        self.segment.push(Append::Const(bytes.to_vec()));
        self.segment_len += bytes.len();
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    fn assert_appendable(&self) {
        assert_eq!(
            self.segment_len % BYTES_PER_HALF,
            0,
            "machine-computed data must start on a 4-byte boundary of the segment, \
             but {} bytes are already absorbed: a constant of length not a multiple \
             of four leaves the dynamic value straddling a half, which needs the \
             byte-level splice that only the statement-absorb leg will build",
            self.segment_len
        );
    }

    /// Use the builder's hash so hash-pinned instruments can override the production default.
    fn is_algebraic(b: &LfmBuilder) -> bool {
        b.wrap_hash() == WrapHash::Algebraic
    }

    /// Whether this builder replays ZisK's Poseidon1 transcript.
    fn is_p1(b: &LfmBuilder) -> bool {
        b.wrap_hash() == WrapHash::Poseidon1
    }

    /// The Poseidon1 arm's [`Self::drive_chain`]: every pending append into
    /// the sponge, in order, under `P1Transcript::append_bytes`' encoding —
    /// the length, then the bytes as 8-byte big-endian felts, the last
    /// zero-padded.
    fn drive_p1(&mut self, b: &mut LfmBuilder) -> super::p1w16_emit::P1SpongeVar {
        let mut sponge = self
            .p1
            .take()
            .unwrap_or_else(|| super::p1w16_emit::P1SpongeVar::new(b));
        for append in core::mem::take(&mut self.segment) {
            match append {
                Append::Const(bytes) => {
                    for v in super::p1_commit::P1Transcript::append_bytes_felts(&bytes) {
                        sponge.put_const(b, v);
                    }
                }
                Append::Bytes { halves, byte_len } => {
                    sponge.put_const(b, FE::from(byte_len as u64));
                    // The 32-byte cells of the big-endian grouping, cut back to
                    // the host's felt count (the rule's 8-byte groups).
                    let felts = byte_len.div_ceil(8);
                    let cells = cells_from_halves_be(b, &halves, byte_len);
                    let lanes: Vec<Felt> = cells.iter().flat_map(|c| b.unpack(*c)).collect();
                    for lane in lanes.into_iter().take(felts) {
                        sponge.put_felt(b, lane);
                    }
                }
            }
        }
        self.segment_len = 0;
        sponge
    }

    /// Drain pending appends in order when a builder is available. Use [`AlgebraicTranscript`]'s
    /// exported rules for length prefixes and payload grouping so replay tracks host encoding.
    fn drive_chain(&mut self, b: &mut LfmBuilder) -> SpongeVar {
        let mut sponge = self.sponge.take().unwrap_or_else(|| SpongeVar::new(b));
        for append in core::mem::take(&mut self.segment) {
            match append {
                Append::Const(bytes) => {
                    for cell in AlgebraicTranscript::append_bytes_cells(&bytes) {
                        let c = b.digest_const(cell);
                        sponge.absorb(b, c.as_cell());
                    }
                }
                Append::Bytes { halves, byte_len } => {
                    // The rule applied to a payload of the same LENGTH: it fixes
                    // the prefix cell and the payload cell COUNT, neither of
                    // which depends on the payload's value. Asserting the count
                    // is what keeps the gadget below honest if the rule moves.
                    let rule = AlgebraicTranscript::append_bytes_cells(&vec![0u8; byte_len]);
                    let prefix = b.digest_const(rule[0]);
                    sponge.absorb(b, prefix.as_cell());
                    let cells = cells_from_halves_be(b, &halves, byte_len);
                    assert_eq!(
                        cells.len(),
                        rule.len() - 1,
                        "the machine's payload cell count must be the host rule's"
                    );
                    for cell in cells {
                        sponge.absorb(b, cell);
                    }
                }
            }
        }
        self.segment_len = 0;
        sponge
    }

    /// Append runtime halves at an unaligned cursor. [`TranscriptReplay::pack_segment`] knows the
    /// offset and calls [`split_half`] to splice across each boundary.
    pub fn append_halves_misaligned(&mut self, halves: &[Felt]) {
        self.segment.push(Append::Bytes {
            halves: halves.to_vec(),
            byte_len: BYTES_PER_HALF * halves.len(),
        });
        self.segment_len += BYTES_PER_HALF * halves.len();
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Absorb exactly `byte_len` bytes from `ceil(byte_len / 4)` halves. [`Packer::push_masked`]
    /// pins unused high bytes to zero so partial public output has the claimed length.
    pub fn append_bytes_misaligned(&mut self, halves: &[Felt], byte_len: usize) {
        assert_eq!(
            halves.len(),
            byte_len.div_ceil(BYTES_PER_HALF),
            "byte_len must match the supplied halves"
        );
        self.segment.push(Append::Bytes {
            halves: halves.to_vec(),
            byte_len,
        });
        self.segment_len += byte_len;
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Pack at the segment cursor. Aligned runtime halves pass through without instructions and
    /// unaligned halves are spliced.
    fn pack_segment(&self, b: &mut LfmBuilder) -> Vec<Felt> {
        let mut pieces = Vec::with_capacity(self.segment.len());
        for append in &self.segment {
            append.push_pieces(&mut pieces);
        }
        pack_pieces(&pieces, b)
    }

    /// The byte squeeze resets the segment to the reversed digest and returns those same bytes. It
    /// also invalidates the output buffer. The algebraic arm returns the state cell and advances
    /// the chain with its own squeeze.
    pub fn sample(&mut self, b: &mut LfmBuilder) -> edsl::WrapDigest {
        let Some(h) = b.wrap_hash().byte_hash() else {
            let mut sponge = self.drive_chain(b);
            let c = sponge.squeeze_cell(b);
            self.sponge = Some(sponge);
            return edsl::WrapDigest::from_cell(c);
        };
        let (_plain, rev) = self.squeeze(b, h);
        self.buf = None;
        self.out_pos = SQUEEZE_LEN;
        edsl::WrapDigest::from_pair(rev[0], rev[1])
    }

    /// One squeeze: emits the keccak row over the current segment, sets the
    /// segment to the reversed digest, and hands back both digests — the plain
    /// one because candidates are read off it, the reversed one because it is
    /// what `sample()` returns.
    fn squeeze(
        &mut self,
        b: &mut LfmBuilder,
        h: ByteWrapHash,
    ) -> (edsl::WrapDigest, [Cell; DIGEST_WORDS]) {
        let packed = self.pack_segment(b);
        let (plain, rev) = edsl::wrap_hash_bytes_with_rev(b, h, &packed, self.segment_len);
        // The transcript absorbs the reversed bytes into a freshly reset hasher,
        // so they are the WHOLE of the next segment, not a suffix of this one.
        let mut halves = Vec::with_capacity(SQUEEZE_HALVES);
        for w in rev {
            halves.extend_from_slice(&b.unpack(w));
        }
        self.segment = vec![Append::Bytes {
            halves,
            byte_len: SQUEEZE_LEN,
        }];
        self.segment_len = SQUEEZE_LEN;
        (plain, rev)
    }

    /// Refill the output buffer with one squeeze, as `next_sample_u64` does.
    fn refill(&mut self, b: &mut LfmBuilder, h: ByteWrapHash) {
        let (plain, _rev) = self.squeeze(b, h);
        self.buf = Some(SqueezeBuf {
            words: plain,
            lanes: [None; DIGEST_WORDS],
        });
        self.out_pos = 0;
    }

    /// Take one 64-bit byte-stream candidate, refilling as needed. Keep two `u32` halves until
    /// [`TranscriptReplay::sample_felt`] checks canonicity. Candidates at or above `p` have no
    /// single-felt representation; power-of-two draws can still read their low bits.
    pub fn next_candidate(&mut self, b: &mut LfmBuilder, h: ByteWrapHash) -> Candidate {
        if self.out_pos + CANDIDATE_BYTES > SQUEEZE_LEN {
            self.refill(b, h);
        }
        debug_assert_eq!(
            self.out_pos % CANDIDATE_BYTES,
            0,
            "candidates are the buffer's only consumer, so out_pos moves in 8s"
        );
        let i = self.out_pos / CANDIDATE_BYTES;
        debug_assert!(i < CANDIDATES_PER_SQUEEZE);
        // Candidate i is the plain digest's u64 lane 3 − i (the reversal
        // cancellation), and lane j is halves 2j (low) and 2j + 1 (high).
        let lo = self.half(b, 2 * (CANDIDATES_PER_SQUEEZE - 1 - i));
        let hi = self.half(b, 2 * (CANDIDATES_PER_SQUEEZE - 1 - i) + 1);
        self.out_pos += CANDIDATE_BYTES;
        Candidate { lo, hi }
    }

    /// Half `h` of the buffered digest: lane `h % 4` of word `h / 4`, unpacking
    /// that word on first use.
    fn half(&mut self, b: &mut LfmBuilder, h: usize) -> Felt {
        let buf = self
            .buf
            .as_mut()
            .expect("next_candidate refills before reading");
        let (w, l) = (h / 4, h % 4);
        let lanes = match buf.lanes[w] {
            Some(lanes) => lanes,
            None => {
                let lanes = b.unpack(buf.words[w]);
                buf.lanes[w] = Some(lanes);
                lanes
            }
        };
        lanes[l]
    }

    /// Follow the host's [`candidates_per_coordinate`]. Keccak consumes one candidate in the
    /// straight-line program. A fixed schedule consumes all `n` candidates and takes the first
    /// canonical one. If every candidate misses, the host redraws and the program has no witness.
    /// Fixed consumption keeps refills synchronized. Power-of-two draws use one raw candidate.
    pub fn sample_felt(&mut self, b: &mut LfmBuilder) -> Felt {
        if Self::is_p1(b) {
            let mut sponge = self.drive_p1(b);
            let f = sponge.squeeze(b);
            self.p1 = Some(sponge);
            return f;
        }
        let Some(h) = b.wrap_hash().byte_hash() else {
            // Algebraic base draw for instruments. Production extension draws take three lanes from
            // one cell.
            let mut sponge = self.drive_chain(b);
            let c = sponge.squeeze_cell(b);
            self.sponge = Some(sponge);
            let [lane0, _, _, _] = b.unpack(c);
            return lane0;
        };
        let n = candidates_per_coordinate(b.wrap_hash());
        let candidates: Vec<Candidate> = (0..n).map(|_| self.next_candidate(b, h)).collect();
        felt_of_candidates(b, &candidates)
    }

    /// Draw a cubic extension in the host's coordinate order 0, 1, 2.
    pub fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
        if Self::is_p1(b) {
            // `sample_field_element`: three consecutive squeezed felts.
            let mut sponge = self.drive_p1(b);
            let c: [Felt; 3] = core::array::from_fn(|_| sponge.squeeze(b));
            self.p1 = Some(sponge);
            return b.pack_ext(c[0], c[1], c[2]);
        }
        if Self::is_algebraic(b) {
            // The algebraic host reads all three canonical coordinates from one squeezed cell.
            let mut sponge = self.drive_chain(b);
            let e = sponge.squeeze_ext(b);
            self.sponge = Some(sponge);
            return e;
        }
        let a0 = self.sample_felt(b);
        let a1 = self.sample_felt(b);
        let a2 = self.sample_felt(b);
        b.pack_ext(a0, a1, a2)
    }

    /// Take the low `nbits ≤ 32` of one candidate. At a power-of-two bound the host rejection
    /// threshold is zero, so even candidates at or above `p` are valid.
    ///
    /// Keep the draw for `nbits = 0`. It returns the only index, zero, but still advances the host
    /// buffer or chain. Compare a later draw to detect drift; comparing the zero index alone
    /// cannot.
    pub fn sample_u64_pow2(&mut self, b: &mut LfmBuilder, nbits: usize) -> Vec<Bit> {
        assert!(
            nbits <= 32,
            "sample_u64_pow2: nbits must be at most 32, got {nbits} — above 32 the \
             answer would span both halves of the candidate"
        );
        if Self::is_p1(b) {
            // `P1Transcript::sample_u64`: one squeezed felt, canonical, masked —
            // the low `nbits` of its canonical decomposition.
            let mut sponge = self.drive_p1(b);
            let f = sponge.squeeze(b);
            self.p1 = Some(sponge);
            return b.bit_dec(f, nbits);
        }
        let Some(h) = b.wrap_hash().byte_hash() else {
            // `sample_u64` at a power-of-two bound is `canonical(cell[0]) &
            // (bound − 1)` — the low `nbits` of lane 0, which is exactly what
            // `squeeze_bits` decomposes. Constant consumption either way: one
            // cell, no rejection.
            let mut sponge = self.drive_chain(b);
            let bits = sponge.squeeze_bits(b, nbits);
            self.sponge = Some(sponge);
            return bits;
        };
        let c = self.next_candidate(b, h);
        b.bit_dec(c.lo, nbits)
    }

    /// Read the digest without advancing the segment or output cursor. Grinding reads this state
    /// before absorbing the nonce.
    pub fn state(&mut self, b: &mut LfmBuilder) -> edsl::WrapDigest {
        if Self::is_p1(b) {
            // `P1Transcript::state`: lanes 0..4 after flushing a COPY.
            let sponge = self.drive_p1(b);
            let cell = sponge.digest(b);
            self.p1 = Some(sponge);
            return edsl::WrapDigest::from_cell(cell);
        }
        let Some(h) = b.wrap_hash().byte_hash() else {
            // Drain pending absorbs before observing the algebraic state. The observation leaves
            // the next squeeze at that state.
            let sponge = self.drive_chain(b);
            let cell = sponge.state();
            self.sponge = Some(sponge);
            return edsl::WrapDigest::from_cell(cell);
        };
        let packed = self.pack_segment(b);
        edsl::wrap_hash_bytes(b, h, &packed, self.segment_len)
    }

    /// Emit-time buffer position, for tests that pin the consumption schedule.
    pub fn out_pos(&self) -> usize {
        self.out_pos
    }

    /// Emit-time segment length in bytes, for the same reason.
    pub fn segment_len(&self) -> usize {
        self.segment_len
    }
}

/// Require a canonical candidate. For `u32` halves, `hi·2^32 + lo ≥ p` iff `hi` is maximal and `lo`
/// is nonzero. `LFM_BALU` enforces `B·OUT = A`, so dividing `lo` by the gap from maximal `hi`
/// forces `lo = 0` exactly when the gap vanishes.
///
/// The hash chip supplies the half bounds through byte recomposition: BITWISE for Keccak and
/// BLAKE3, and feed-forward XOR for the lean head. Selection preserves that bound. A hinted half
/// needs its own check at the consumer, or the field predicate need not represent the integer
/// comparison.
pub fn assert_canonical(b: &mut LfmBuilder, c: Candidate) {
    let hi_max = b.felt_const(FE::from(HI_MAX));
    let g = b.sub(hi_max, c.hi);
    let _ = b.div(c.lo, g);
}

/// Select the first in-range candidate in the fixed draw group. If all miss, return the last
/// candidate to [`assert_canonical`] so the machine rejects a group the host would redraw.
pub fn felt_of_candidates(b: &mut LfmBuilder, candidates: &[Candidate]) -> Felt {
    let n = candidates.len();
    // Preserve the last candidate on a total miss so canonicity fails.
    let mut chosen = *candidates.last().expect("at least one candidate");
    for candidate in candidates[..n - 1].iter().rev() {
        let out_of_range = candidate_out_of_range(b, *candidate);
        // `select(bit, l, r)` yields `l` first when the bit is 0 and `r`
        // first when it is 1, so `l = candidate`, `r = chosen` gives
        // "this candidate if it is in range, else what we had".
        let (lo, _) = b.select(out_of_range, candidate.lo.as_cell(), chosen.lo.as_cell());
        let (hi, _) = b.select(out_of_range, candidate.hi.as_cell(), chosen.hi.as_cell());
        // Both halves are `Select` outputs of `u32` cells, so they are the
        // `u32`s the hash chip range-checked — which is what
        // `assert_canonical`'s derivation needs.
        chosen = Candidate {
            lo: Felt(lo.addr()),
            hi: Felt(hi.addr()),
        };
    }
    assert_canonical(b, chosen);
    candidate_to_felt(b, chosen)
}

/// Recombine after [`assert_canonical`]. Without the bound the integer can wrap in the field, for
/// example `p` becomes zero.
pub fn candidate_to_felt(b: &mut LfmBuilder, c: Candidate) -> Felt {
    let two32 = b.felt_const(FE::from(1u64 << 32));
    b.mul_add(c.hi, two32, c.lo)
}

// =============================== the packer ===============================

/// The half currently under construction.
enum Partial {
    /// Its bytes so far, all compile-time. Always fewer than four.
    Const(Vec<u8>),
    /// A machine value occupying the LOW `filled` bytes of the half, with
    /// `filled` in `1..4`. Its unfilled high bytes are zero, so completing it is
    /// an addition rather than an or.
    Mixed(Felt, usize),
}

/// Emits a segment's `u32` halves from a byte-granular walk of its pieces.
struct Packer {
    out: Vec<Felt>,
    partial: Partial,
}

/// The little-endian value of up to four bytes.
fn le_value(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .enumerate()
        .fold(0u64, |acc, (i, &v)| acc | (u64::from(v) << (8 * i)))
}

impl Packer {
    fn filled(&self) -> usize {
        match &self.partial {
            Partial::Const(v) => v.len(),
            Partial::Mixed(_, f) => *f,
        }
    }

    fn push_const(&mut self, b: &mut LfmBuilder, bytes: &[u8]) {
        for &byte in bytes {
            match core::mem::replace(&mut self.partial, Partial::Const(Vec::new())) {
                Partial::Const(mut v) => {
                    v.push(byte);
                    if v.len() == BYTES_PER_HALF {
                        let c = b.felt_const(FE::from(le_value(&v)));
                        self.out.push(c);
                        v.clear();
                    }
                    self.partial = Partial::Const(v);
                }
                Partial::Mixed(m, filled) => {
                    // The byte lands above what is already there, and the high
                    // bytes are zero, so `add` is exactly an or.
                    let w = b.felt_const(FE::from(u64::from(byte) << (8 * filled)));
                    let m = b.add(m, w);
                    if filled + 1 == BYTES_PER_HALF {
                        self.out.push(m);
                        self.partial = Partial::Const(Vec::new());
                    } else {
                        self.partial = Partial::Mixed(m, filled + 1);
                    }
                }
            }
        }
    }

    /// Merges `v` into the half under construction at byte offset `filled`.
    /// The destination's higher bytes are zero, so `mul_add` is exactly an or.
    fn merge(&mut self, b: &mut LfmBuilder, v: Felt, filled: usize) -> Felt {
        let shift = b.felt_const(FE::from(1u64 << (8 * filled)));
        match core::mem::replace(&mut self.partial, Partial::Const(Vec::new())) {
            Partial::Const(c) => {
                let base = b.felt_const(FE::from(le_value(&c)));
                b.mul_add(v, shift, base)
            }
            Partial::Mixed(m, _) => b.mul_add(v, shift, m),
        }
    }

    /// Places a machine value carrying `nbytes` live bytes at the cursor.
    ///
    /// One routine covers both a whole half (`nbytes == 4`) and the masked tail
    /// of an odd-length byte string, because they differ only in width.
    fn push_partial(&mut self, b: &mut LfmBuilder, v: Felt, nbytes: usize) {
        debug_assert!((1..=BYTES_PER_HALF).contains(&nbytes));
        let filled = self.filled();
        if filled == 0 {
            // Nothing to merge with: `v` already sits in the low bytes of a
            // fresh half and its high bytes are zero. No instructions — the path
            // every aligned program takes, which must stay free or every
            // registered digest moves.
            if nbytes == BYTES_PER_HALF {
                self.out.push(v);
            } else {
                self.partial = Partial::Mixed(v, nbytes);
            }
            return;
        }
        let room = BYTES_PER_HALF - filled;
        if nbytes < room {
            let merged = self.merge(b, v, filled);
            self.partial = Partial::Mixed(merged, filled + nbytes);
        } else if nbytes == room {
            let merged = self.merge(b, v, filled);
            self.out.push(merged);
            self.partial = Partial::Const(Vec::new());
        } else {
            // Crosses the boundary: the low `room` bytes finish this half and
            // the rest opens the next.
            let (lo, hi) = split_half(b, v, room);
            let merged = self.merge(b, lo, filled);
            self.out.push(merged);
            self.partial = Partial::Mixed(hi, nbytes - room);
        }
    }

    fn push_half(&mut self, b: &mut LfmBuilder, d: Felt) {
        self.push_partial(b, d, BYTES_PER_HALF);
    }

    /// Mask to the live bytes and pin the unused bytes to zero. Otherwise a hinted high byte can
    /// alter the absorbed string beyond its declared length.
    fn push_masked(&mut self, b: &mut LfmBuilder, v: Felt, nbytes: usize) {
        let (lo, hi) = split_half(b, v, nbytes);
        let zero = b.felt_const(FE::zero());
        b.assert_eq(hi, zero);
        self.push_partial(b, lo, nbytes);
    }

    fn finish(mut self, b: &mut LfmBuilder) -> Vec<Felt> {
        match self.partial {
            // A trailing partial half's unused high bytes are zero either way,
            // which is the property `edsl::keccak256` needs to merge the padding
            // constant with an `add`.
            Partial::Const(v) if v.is_empty() => {}
            Partial::Const(v) => {
                let c = b.felt_const(FE::from(le_value(&v)));
                self.out.push(c);
            }
            Partial::Mixed(m, _) => self.out.push(m),
        }
        self.out
    }
}

/// Split at a byte boundary with disjoint weighted sums of canonical bits. Keep recomposition:
/// `BitDec` allows values up to `p − 1`, so only equality to the two pieces proves that the input
/// fits four bytes.
pub fn split_half(b: &mut LfmBuilder, d: Felt, k: usize) -> (Felt, Felt) {
    assert!(
        (1..BYTES_PER_HALF).contains(&k),
        "split_half: k must be in 1..4, got {k}"
    );
    let bits = b.bit_dec(d, 8 * BYTES_PER_HALF);
    let lo = edsl::bits_to_felt(b, &bits[..8 * k]);
    let hi = edsl::bits_to_felt(b, &bits[8 * k..]);
    let shift = b.felt_const(FE::from(1u64 << (8 * k)));
    let recomposed = b.mul_add(hi, shift, lo);
    b.assert_eq(d, recomposed);
    (lo, hi)
}

/// Render a felt as the transcript's two little-endian halves of its big-endian byte string:
/// `byteswap32(hi)` then `byteswap32(lo)`. [`LfmBuilder::bit_dec_be_halves`] computes the byte
/// permutations directly in the bit-decomposition bus coefficients.
pub fn felt_be_halves(b: &mut LfmBuilder, v: Felt) -> [Felt; 2] {
    b.bit_dec_be_halves(v)
}

/// Recover the algebraic payload by grouping big-endian bytes. Canonical roots bypass this work
/// because serializing their four felts and decoding those bytes recovers the same cell. Arbitrary
/// byte fields still need grouping, and a noncanonical group reduces mod `p`.
fn cells_from_halves_be(b: &mut LfmBuilder, halves: &[Felt], byte_len: usize) -> Vec<Cell> {
    assert_eq!(
        halves.len(),
        byte_len.div_ceil(BYTES_PER_HALF),
        "byte_len must match the supplied halves"
    );

    let byte_radix = b.felt_const(FE::from(1u64 << 8));
    let mut bytes: Vec<Felt> = Vec::with_capacity(byte_len);
    for (h, half) in halves.iter().enumerate() {
        let live = (byte_len - h * BYTES_PER_HALF).min(BYTES_PER_HALF);
        let bits = b.bit_dec(*half, 8 * live);
        let half_bytes: Vec<Felt> = (0..live)
            .map(|t| edsl::bits_to_felt(b, &bits[8 * t..8 * t + 8]))
            .collect();
        // The half IS its live bytes: `bit_dec` exposes only the low `8·live`
        // bits and leaves the rest free, so without this a half at or above
        // `2^(8·live)` (a hinted one: `hint_public_words`) would absorb the
        // bytes of its low bits while the caller uses its whole value.
        let mut recomposed = half_bytes[live - 1];
        for byte in half_bytes[..live - 1].iter().rev() {
            recomposed = b.mul_add(recomposed, byte_radix, *byte);
        }
        b.assert_eq(*half, recomposed);
        bytes.extend(half_bytes);
    }

    let mut felts: Vec<Felt> = Vec::with_capacity(bytes.len().div_ceil(8));
    for group in bytes.chunks(8) {
        let mut acc = group[0];
        for byte in &group[1..] {
            acc = b.mul_add(acc, byte_radix, *byte);
        }
        if group.len() < 8 {
            let shift = b.felt_const(FE::from(1u64 << (8 * (8 - group.len()))));
            acc = b.mul(acc, shift);
        }
        felts.push(acc);
    }

    // A cell is four felts and a short final cell is zero-filled, again matching
    // `bytes_to_cell`'s buffer rather than restating a convention.
    let zero = b.felt_const(FE::zero());
    while !felts.len().is_multiple_of(4) {
        felts.push(zero);
    }
    felts
        .chunks(4)
        .map(|c| b.pack_word([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A 64-bit candidate is out of range with probability `(2^64 − p)/2^64`. Power-of-two index draws
/// accept any candidate.
pub fn reject_probability_per_candidate() -> f64 {
    ((1u64 << 32) - 1) as f64 / 2f64.powi(64)
}

/// Union bound for a one-candidate schedule. Count three base draws per cubic-extension challenge.
pub fn reject_probability_per_proof(base_draws: usize) -> f64 {
    base_draws as f64 * reject_probability_per_candidate()
}

/// Pack at the byte cursor. Aligned runtime halves pass through without instructions and unaligned
/// halves are spliced.
fn pack_pieces(pieces: &[SegPiece], b: &mut LfmBuilder) -> Vec<Felt> {
    let mut p = Packer {
        out: Vec::new(),
        partial: Partial::Const(Vec::new()),
    };
    for piece in pieces {
        match piece {
            SegPiece::Const(bytes) => p.push_const(b, bytes),
            SegPiece::Halves(halves) => {
                for h in halves {
                    p.push_half(b, *h);
                }
            }
            SegPiece::Partial(v, nbytes) => p.push_masked(b, *v, *nbytes),
        }
    }
    p.finish(b)
}

/// Hash a structured byte string directly with the same cursor-aware packer as transcript segments.
/// The 22-byte `PROGRAM_ID_TAG` makes following runtime halves straddle boundaries.
#[derive(Default)]
pub struct ByteString {
    pieces: Vec<SegPiece>,
    len: usize,
}

impl ByteString {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append compile-time constant bytes, any length, any alignment.
    pub fn push_const(&mut self, bytes: &[u8]) {
        self.pieces.push(SegPiece::Const(bytes.to_vec()));
        self.len += bytes.len();
    }

    /// Append `4 · halves.len()` machine-computed bytes at any alignment.
    pub fn push_halves(&mut self, halves: &[Felt]) {
        self.pieces.push(SegPiece::Halves(halves.to_vec()));
        self.len += BYTES_PER_HALF * halves.len();
    }

    /// Append `byte_len` machine-computed bytes carried in
    /// `ceil(byte_len / 4)` halves, masking the trailing partial half.
    pub fn push_bytes(&mut self, halves: &[Felt], byte_len: usize) {
        assert_eq!(
            halves.len(),
            byte_len.div_ceil(BYTES_PER_HALF),
            "byte_len must match the supplied halves"
        );
        let full = byte_len / BYTES_PER_HALF;
        let rem = byte_len % BYTES_PER_HALF;
        if full > 0 {
            self.pieces.push(SegPiece::Halves(halves[..full].to_vec()));
        }
        if rem > 0 {
            self.pieces.push(SegPiece::Partial(halves[full], rem));
        }
        self.len += byte_len;
    }

    /// Bytes the string will hash — its own accounting, so a test can pin the
    /// resulting alignment rather than trust prose.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Keccak over the assembled bytes. `recursion::program_id_from_digest` names
    /// `PlatformKeccak256`, so changing this to the configured wrap hash would break program
    /// identity for attestation consumers.
    pub fn keccak256(&self, b: &mut LfmBuilder) -> [Cell; DIGEST_WORDS] {
        let packed = pack_pieces(&self.pieces, b);
        edsl::keccak256(b, &packed, self.len)
    }

    /// Hash with the configured byte hash, as grinding does through `GrindingDigest<H>`. An
    /// algebraic caller handles its encoding before constructing a byte string.
    pub fn wrap_hash(&self, b: &mut LfmBuilder, h: ByteWrapHash) -> edsl::WrapDigest {
        let packed = pack_pieces(&self.pieces, b);
        edsl::wrap_hash_bytes(b, h, &packed, self.len)
    }
}

/// Read the draw schedule from the host `TranscriptHash` implementations. For an unbounded host
/// loop, [`TranscriptReplay::sample_felt`] emits one draw and a canonicity assertion.
fn candidates_per_coordinate(hash: WrapHash) -> usize {
    use crypto::fiat_shamir::transcript_hash::{
        Blake3TranscriptHash, KeccakTranscriptHash, TranscriptHash,
    };
    let schedule = match hash {
        WrapHash::Keccak => KeccakTranscriptHash::CANDIDATES_PER_COORDINATE,
        // The STARK pipeline's BLAKE3 sponge and the 7-round base's
        // (`Blake3StdTranscriptHash`, the WHIR base proof's transcript) share
        // one schedule: the const below refuses a build where they part.
        WrapHash::Blake3 => Blake3TranscriptHash::CANDIDATES_PER_COORDINATE,
        // An algebraic squeeze yields canonical felts by construction.
        WrapHash::Algebraic => {
            super::algebraic_commit::AlgebraicRpxTranscriptHash::CANDIDATES_PER_COORDINATE
        }
        // ZisK's transcript squeezes canonical felts too: one per coordinate.
        WrapHash::Poseidon1 => {
            <super::p1_commit::P1TranscriptHash as TranscriptHash>::CANDIDATES_PER_COORDINATE
        }
    };
    schedule.map_or(1, core::num::NonZeroUsize::get)
}

// The byte arm replays the 7-round base's transcript with the schedule read
// from `Blake3TranscriptHash`: the two must draw alike.
const _: () = {
    use crypto::fiat_shamir::transcript_hash::{
        Blake3StdTranscriptHash, Blake3TranscriptHash, TranscriptHash,
    };
    let (a, b) = (
        Blake3TranscriptHash::CANDIDATES_PER_COORDINATE,
        Blake3StdTranscriptHash::CANDIDATES_PER_COORDINATE,
    );
    assert!(
        matches!((a, b), (Some(x), Some(y)) if x.get() == y.get()),
        "the BLAKE3 sponges' candidate schedules differ"
    );
};

/// Return the reject bit for two `u32` halves. [`edsl::is_nonzero`] detects a zero gap from maximal
/// `hi`, then tests `lo` masked by that equality. With the half bounds from [`assert_canonical`],
/// this is the host's integer comparison.
pub fn candidate_out_of_range(b: &mut LfmBuilder, c: Candidate) -> Bit {
    let hi_max = b.felt_const(FE::from(HI_MAX));
    let one = b.felt_const(FE::one());
    let g = b.sub(hi_max, c.hi);
    let hi_not_max = edsl::is_nonzero(b, g);
    let hi_is_max = b.sub(one, hi_not_max.as_felt());
    let witness = b.mul(hi_is_max, c.lo);
    edsl::is_nonzero(b, witness)
}
