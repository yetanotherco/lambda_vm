//! Replay the host transcript in LFM. The emitter fixes absorb order, squeeze positions and refills
//! in the program. The machine computes the values.
//!
//! The byte sampler reads candidate `i` from lane `3 − i` of the plain digest. The digest reversal
//! and big-endian candidate read cancel. Keep the reversed digest for reabsorption and
//! [`TranscriptReplay::sample`]. Each candidate stays in two halves until [`assert_canonical`]
//! enforces the Goldilocks bound.
//!
//! Byte packing happens per segment, so adjacent constants share a cursor.
//!
//! The program fixes candidate consumption. If all candidates for a coordinate miss, the host
//! redraws and the machine has no witness.

use crate::tables::types::FE;

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::edsl::{self, WrapHash};
use super::keccak_host::{BYTES_PER_HALF, SQUEEZE_LEN};
use super::layout::b3l::DIGEST_WORDS;

/// `u32` halves in one 32-byte squeeze.
const SQUEEZE_HALVES: usize = SQUEEZE_LEN / BYTES_PER_HALF;

/// Bytes in one 64-bit candidate.
const CANDIDATE_BYTES: usize = 8;

/// Candidates one squeeze yields.
const CANDIDATES_PER_SQUEEZE: usize = SQUEEZE_LEN / CANDIDATE_BYTES;

/// `2^32 − 1` — the only `hi` half that can put a candidate at or above `p`.
const HI_MAX: u64 = 0xFFFF_FFFF;

/// One host `append_bytes` call; the byte stream concatenates them.
#[derive(Clone)]
enum Append {
    /// Compile-time bytes, any length, any alignment.
    Const(Vec<u8>),
    /// Machine-computed bytes carried as `u32` halves, four bytes each
    /// little-endian: every producer appends whole halves.
    Bytes { halves: Vec<Felt> },
}

impl Append {
    /// The byte arm's view: appends flattened into packer pieces, boundaries
    /// discarded because the byte stream does not have them.
    fn push_pieces(&self, out: &mut Vec<SegPiece>) {
        match self {
            Append::Const(bytes) => out.push(SegPiece::Const(bytes.clone())),
            Append::Bytes { halves } => {
                if !halves.is_empty() {
                    out.push(SegPiece::Halves(halves.clone()));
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
    words: edsl::WrapDigest,
    lanes: [Option<[Felt; 4]>; DIGEST_WORDS],
}

/// The replay state at a squeeze boundary, everything a consumer resuming the transcript needs:
/// the pending segment (one squeeze's reversed digest as eight `u32` halves; its true length is
/// [`SQUEEZE_LEN`]), the output buffer (the plain digest's two words, `None` when empty) and the
/// candidate cursor (`out_pos`, an emit-time constant: a program position, not a cell). The cells
/// are what a counted routine selects between; two states can be selected only at one cursor.
#[derive(Clone, Debug)]
pub struct SqueezedState {
    pub halves: Vec<Felt>,
    pub buf: Option<edsl::WrapDigest>,
    pub out_pos: usize,
}

/// A clone implements the host's per-table fork. It copies pending constants and cell handles
/// without re-emitting the shared prefix.
#[derive(Clone)]
pub struct TranscriptReplay {
    /// The pending appends — the hasher's unfinalized input. Turned into halves
    /// at the squeeze, never at the append.
    segment: Vec<Append>,
    /// The segment's length in BYTES: what decides the final block's length
    /// and where every half boundary falls.
    segment_len: usize,
    buf: Option<SqueezeBuf>,
    /// Bytes already handed out of the buffer; `SQUEEZE_LEN` means "empty, the
    /// next candidate forces a squeeze".
    out_pos: usize,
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
        });
        self.segment_len += BYTES_PER_HALF * halves.len();
        // Absorbing invalidates the buffer: a later challenge must depend on
        // this input, so bytes squeezed before it are dropped.
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Absorb one 32-byte commitment: its words' `u32` halves.
    pub fn append_root_cells(&mut self, b: &mut LfmBuilder, cells: &[Cell]) {
        let mut halves = Vec::with_capacity(4 * cells.len());
        for c in cells {
            halves.extend_from_slice(&b.unpack(*c));
        }
        self.append_halves(&halves);
    }

    /// [`Self::append_root_cells`] where the cursor is not 4-byte aligned — the
    /// statement leg's position.
    pub fn append_root_cells_misaligned(&mut self, b: &mut LfmBuilder, cells: &[Cell]) {
        let mut halves = Vec::with_capacity(4 * cells.len());
        for c in cells {
            halves.extend_from_slice(&b.unpack(*c));
        }
        self.append_halves_misaligned(&halves);
    }

    /// Absorb a two-word digest as one append.
    pub fn append_digest(&mut self, b: &mut LfmBuilder, words: &[Cell; DIGEST_WORDS]) {
        let mut halves = Vec::with_capacity(4 * DIGEST_WORDS);
        for w in words {
            halves.extend_from_slice(&b.unpack(*w));
        }
        self.append_halves(&halves);
    }

    /// Match the host's canonical eight-byte big-endian encoding ([`felt_be_halves`]).
    pub fn append_felt(&mut self, b: &mut LfmBuilder, v: Felt) {
        let halves = felt_be_halves(b, v);
        self.append_halves(&halves);
    }

    /// Absorb the three coordinates in order 0, 1, 2 as one host call. Each streams eight
    /// big-endian bytes.
    pub fn append_ext(&mut self, b: &mut LfmBuilder, coords: [Felt; 3]) {
        for c in coords {
            self.append_felt(b, c);
        }
    }

    /// Queue constant bytes at any cursor. On the byte arm pack the whole segment at squeeze time,
    /// so a constant tail can share a half with the next append. Use the misaligned append for
    /// runtime halves that straddle this boundary.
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

    /// Append runtime halves at an unaligned cursor. [`TranscriptReplay::pack_segment`] knows the
    /// offset and calls [`split_half`] to splice across each boundary.
    pub fn append_halves_misaligned(&mut self, halves: &[Felt]) {
        self.segment.push(Append::Bytes {
            halves: halves.to_vec(),
        });
        self.segment_len += BYTES_PER_HALF * halves.len();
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
    /// also invalidates the output buffer.
    pub fn sample(&mut self, b: &mut LfmBuilder) -> edsl::WrapDigest {
        let (_plain, rev) = self.squeeze(b);
        self.buf = None;
        self.out_pos = SQUEEZE_LEN;
        edsl::WrapDigest::from_pair(rev[0], rev[1])
    }

    /// One squeeze: emits the hash rows over the current segment, sets the
    /// segment to the reversed digest, and hands back both digests — the plain
    /// one because candidates are read off it, the reversed one because it is
    /// what `sample()` returns.
    fn squeeze(&mut self, b: &mut LfmBuilder) -> (edsl::WrapDigest, [Cell; DIGEST_WORDS]) {
        let packed = self.pack_segment(b);
        let (plain, rev) = edsl::wrap_hash_bytes_with_rev(b, &packed, self.segment_len);
        // The transcript absorbs the reversed bytes into a freshly reset hasher,
        // so they are the WHOLE of the next segment, not a suffix of this one.
        let mut halves = Vec::with_capacity(SQUEEZE_HALVES);
        for w in rev {
            halves.extend_from_slice(&b.unpack(w));
        }
        self.segment = vec![Append::Bytes { halves }];
        self.segment_len = SQUEEZE_LEN;
        (plain, rev)
    }

    /// Refill the output buffer with one squeeze, as `next_sample_u64` does.
    fn refill(&mut self, b: &mut LfmBuilder) {
        let (plain, _rev) = self.squeeze(b);
        self.buf = Some(SqueezeBuf {
            words: plain,
            lanes: [None; DIGEST_WORDS],
        });
        self.out_pos = 0;
    }

    /// Take one 64-bit byte-stream candidate, refilling as needed. Keep two `u32` halves until
    /// [`TranscriptReplay::sample_felt`] checks canonicity. Candidates at or above `p` have no
    /// single-felt representation; power-of-two draws can still read their low bits.
    pub fn next_candidate(&mut self, b: &mut LfmBuilder) -> Candidate {
        if self.out_pos + CANDIDATE_BYTES > SQUEEZE_LEN {
            self.refill(b);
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

    /// Follow the host's [`candidates_per_coordinate`]. A fixed schedule consumes all `n` candidates and takes the first
    /// canonical one. If every candidate misses, the host redraws and the program has no witness.
    /// Fixed consumption keeps refills synchronized. Power-of-two draws use one raw candidate.
    pub fn sample_felt(&mut self, b: &mut LfmBuilder) -> Felt {
        let n = candidates_per_coordinate(b.wrap_hash());
        let candidates: Vec<Candidate> = (0..n).map(|_| self.next_candidate(b)).collect();
        felt_of_candidates(b, &candidates)
    }

    /// Draw a cubic extension in the host's coordinate order 0, 1, 2.
    pub fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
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
        let c = self.next_candidate(b);
        b.bit_dec(c.lo, nbits)
    }

    /// Read the digest without advancing the segment or output cursor. Grinding reads this state
    /// before absorbing the nonce.
    pub fn state(&mut self, b: &mut LfmBuilder) -> edsl::WrapDigest {
        let packed = self.pack_segment(b);
        edsl::wrap_hash_bytes(b, &packed, self.segment_len)
    }

    /// The eight halves of the segment when it is exactly one squeeze's reversed digest (the
    /// post-squeeze state); `None` otherwise. With [`Self::from_squeezed_halves`] a counted routine
    /// carries the sponge between rounds as these cells.
    pub fn squeezed_halves(&self) -> Option<Vec<Felt>> {
        match self.segment.as_slice() {
            [Append::Bytes { halves }]
                if self.segment_len == SQUEEZE_LEN && halves.len() == SQUEEZE_HALVES =>
            {
                Some(halves.clone())
            }
            _ => None,
        }
    }

    /// The post-squeeze state over `halves`, output buffer dropped. Equal to the host's only where
    /// the next operation absorbs (an absorb drops the buffer); a draw straight after it would
    /// refill where the host reads its buffer.
    pub fn from_squeezed_halves(halves: Vec<Felt>) -> Self {
        assert_eq!(halves.len(), SQUEEZE_HALVES, "one squeeze's halves");
        Self {
            segment: vec![Append::Bytes { halves }],
            segment_len: SQUEEZE_LEN,
            buf: None,
            out_pos: SQUEEZE_LEN,
        }
    }

    /// The whole post-squeeze replay state ([`SqueezedState`]): the segment's eight halves, its
    /// true length (one squeeze, [`SQUEEZE_LEN`]), the output buffer's plain digest and the
    /// candidate cursor. `None` unless the segment is exactly one squeeze's reversed digest.
    pub fn squeezed_state(&self) -> Option<SqueezedState> {
        let halves = self.squeezed_halves()?;
        Some(SqueezedState {
            halves,
            buf: self.buf.as_ref().map(|b| b.words),
            out_pos: self.out_pos,
        })
    }

    /// Resume replay at `state`: the next absorb, draw or state read is the host's at that point,
    /// a draw reading the carried buffer from the carried cursor.
    pub fn from_squeezed_state(state: SqueezedState) -> Self {
        assert_eq!(state.halves.len(), SQUEEZE_HALVES, "one squeeze's halves");
        assert!(
            state.buf.is_some() || state.out_pos == SQUEEZE_LEN,
            "a cursor inside the buffer needs the buffer"
        );
        Self {
            segment: vec![Append::Bytes {
                halves: state.halves,
            }],
            segment_len: SQUEEZE_LEN,
            buf: state.buf.map(|words| SqueezeBuf {
                words,
                lanes: [None; DIGEST_WORDS],
            }),
            out_pos: state.out_pos,
        }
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
/// The hash chip supplies the half bounds through byte recomposition: BITWISE for the wide
/// BLAKE3 chip, and feed-forward XOR for the lean head. Selection preserves that bound. A hinted half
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

    fn finish(mut self, b: &mut LfmBuilder) -> Vec<Felt> {
        match self.partial {
            // A trailing partial half's unused high bytes are zero either way.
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
        }
    }
    p.finish(b)
}

/// Hash a structured byte string directly with the same cursor-aware packer as transcript segments.
/// A tag of a length that is not a multiple of 4 makes following runtime halves straddle boundaries.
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

    /// Bytes the string will hash — its own accounting, so a test can pin the
    /// resulting alignment rather than trust prose.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Hash with the configured byte hash, as grinding does through `GrindingDigest`. An
    /// algebraic caller handles its encoding before constructing a byte string.
    pub fn wrap_hash(&self, b: &mut LfmBuilder) -> edsl::WrapDigest {
        let packed = pack_pieces(&self.pieces, b);
        edsl::wrap_hash_bytes(b, &packed, self.len)
    }
}

/// Read the draw schedule from the host `TranscriptHash` implementations. For an unbounded host
/// loop, [`TranscriptReplay::sample_felt`] emits one draw and a canonicity assertion.
fn candidates_per_coordinate(hash: WrapHash) -> usize {
    use crypto::fiat_shamir::transcript_hash::{Blake3TranscriptHash, TranscriptHash};
    let schedule = match hash {
        // The STARK pipeline's BLAKE3 sponge and the 7-round base's
        // (`Blake3StdTranscriptHash`, the WHIR base proof's transcript) share
        // one schedule: the const below refuses a build where they part.
        WrapHash::Blake3 => Blake3TranscriptHash::CANDIDATES_PER_COORDINATE,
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
