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

use crate::tables::types::{EXT_DEGREE, FE};

use super::builder::kc_piece::{OutCounts, OutForm};
use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::edsl::{self, WrapHash};
use super::keccak_host::{BYTES_PER_HALF, SQUEEZE_LEN};
use super::layout::b3l::DIGEST_WORDS;

/// `u32` halves in one 32-byte squeeze.
const SQUEEZE_HALVES: usize = SQUEEZE_LEN / BYTES_PER_HALF;

/// The bytes a squeeze carries into the next segment beyond its 32 reversed bytes: BLAKE2b-320's
/// last 8 digest bytes (`Blake2b320Sponge`), none otherwise.
const CARRY_LEN: usize = if cfg!(feature = "blake2b-320") { 8 } else { 0 };

/// A post-squeeze segment's bytes: the carried bytes, then the reversed squeeze.
pub(crate) const POST_SQUEEZE_LEN: usize = CARRY_LEN + SQUEEZE_LEN;

/// A post-squeeze segment's `u32` halves.
pub(crate) const POST_SQUEEZE_HALVES: usize = POST_SQUEEZE_LEN / BYTES_PER_HALF;

/// Bytes in one 64-bit candidate.
const CANDIDATE_BYTES: usize = 8;

/// Candidates one squeeze yields.
const CANDIDATES_PER_SQUEEZE: usize = SQUEEZE_LEN / CANDIDATE_BYTES;

/// `2^32 − 1` — the only `hi` half that can put a candidate at or above `p`.
#[cfg(test)]
const HI_MAX: u64 = 0xFFFF_FFFF;

/// One host `append_bytes` call; the byte stream concatenates them.
#[derive(Clone)]
enum Append {
    /// Compile-time bytes, any length, any alignment.
    Const(Vec<u8>),
    /// Machine-computed bytes carried as `u32` halves, four bytes each
    /// little-endian: every producer appends whole halves.
    Bytes { halves: Vec<Felt> },
    /// Route 2, B2c: halves absorbed only where `present` (a boolean cell) is one. A segment that
    /// holds one is hashed by [`super::route2_sponge::CursorSponge`].
    Cond { halves: Vec<Felt>, present: Felt },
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
            Append::Cond { .. } => {
                unreachable!("a segment with a conditional piece is hashed at a runtime cursor")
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
pub type Candidate = kc_body::tr::Candidate<Felt>;

/// Cache the plain digest's unpacks. The first two candidates read word 1 and the next two read
/// word 0.
#[derive(Clone)]
struct SqueezeBuf {
    words: edsl::WrapDigest,
    lanes: [Option<[Felt; 4]>; DIGEST_WORDS],
}

/// The replay state at a squeeze boundary, everything a consumer resuming the transcript needs:
/// the pending segment (one squeeze's reversed digest as eight `u32` halves, after the carried
/// bytes' two under `blake2b-320`; its true length is [`POST_SQUEEZE_LEN`]), the output buffer (the plain digest's two words, `None` when empty) and the
/// candidate cursor (`out_pos`, an emit-time constant: a program position, not a cell). The cells
/// are what a counted routine selects between; two states can be selected only at one cursor.
#[derive(Clone, Debug)]
pub struct SqueezedState {
    pub halves: Vec<Felt>,
    pub buf: Option<edsl::WrapDigest>,
    pub out_pos: usize,
}

/// A piece's port and output ([`kc_body::piece`]): the halves and the buffer's cells as wires,
/// their counts, the buffer's presence and the cursor as structure words.
impl kc_body::piece::PieceOut<LfmBuilder> for SqueezedState {
    fn put(&self, w: &mut kc_body::piece::Wires<LfmBuilder>) {
        w.felt_run(&self.halves);
        match &self.buf {
            Some(d) => {
                w.tag(1);
                w.cell_run(d.cells());
            }
            None => w.tag(0),
        }
        w.tag(self.out_pos as u64);
    }
    fn take(w: &mut kc_body::piece::Wires<LfmBuilder>) -> Self {
        let n = w.take_tag() as usize;
        let halves = (0..n).map(|_| w.take_felt()).collect();
        let buf = (w.take_tag() == 1).then(|| {
            let n = w.take_tag() as usize;
            let cells: Vec<Cell> = (0..n).map(|_| w.take_cell()).collect();
            edsl::WrapDigest::from_cells(&cells)
        });
        let out_pos = w.take_tag() as usize;
        SqueezedState {
            halves,
            buf,
            out_pos,
        }
    }
}

/// A state's structure as [`TranscriptReplay::from_squeezed_state`] resumes it: one squeeze's
/// halves, the buffer's words when it has one, and a cursor at a candidate, past the last without a
/// buffer. Whether the cursor stands inside a word of the buffer.
fn state_fits(w: &mut OutCounts<'_>) -> Option<bool> {
    let count = |w: &mut OutCounts<'_>, kind, n: usize| {
        (w.tag()? == n as u64).then_some(())?;
        w.wires(kind, n)
    };
    count(w, 0, POST_SQUEEZE_HALVES)?;
    let buf = match w.tag()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    if buf {
        count(w, 3, DIGEST_WORDS)?;
    }
    let out_pos = usize::try_from(w.tag()?).ok()?;
    let at_candidate = out_pos <= SQUEEZE_LEN && out_pos.is_multiple_of(CANDIDATE_BYTES);
    (at_candidate && (buf || out_pos == SQUEEZE_LEN)).then_some(())?;
    Some(buf && half_read_word(out_pos).is_some())
}

/// [`SqueezedState`] with the lanes of the buffer word a draw left half read (its other candidate
/// is the next one), so a transcript resumed from it emits what the one it was taken from would: a
/// piece's port and output ([`kc_body::tr::Transcript::State`]). Every other word of the buffer is
/// read whole or not at all at a candidate boundary, so its lanes are not carried.
#[derive(Clone, Debug)]
pub struct DrawnState {
    pub(crate) state: SqueezedState,
    pub(crate) lanes: Option<[Felt; 4]>,
}

impl kc_body::piece::PieceOut<LfmBuilder> for DrawnState {
    fn put(&self, w: &mut kc_body::piece::Wires<LfmBuilder>) {
        self.state.put(w);
        w.felt_run(self.lanes.as_ref().map_or(&[], |l| &l[..]));
    }
    fn take(w: &mut kc_body::piece::Wires<LfmBuilder>) -> Self {
        let state = SqueezedState::take(w);
        let lanes = (w.take_tag() != 0).then(|| core::array::from_fn(|_| w.take_felt()));
        DrawnState { state, lanes }
    }
}

impl OutForm for DrawnState {
    fn fits(w: &mut OutCounts<'_>) -> Option<()> {
        let lanes = if state_fits(w)? { 4 } else { 0 };
        (w.tag()? == lanes as u64).then_some(())?;
        w.wires(0, lanes)
    }
}

/// The buffer word the candidate at `out_pos` reads, when the one before it read its other half
/// ([`TranscriptReplay::half`]: two candidates a word, the last word first).
fn half_read_word(out_pos: usize) -> Option<usize> {
    let i = out_pos / CANDIDATE_BYTES;
    (i % 2 == 1 && i < CANDIDATES_PER_SQUEEZE).then(|| 2 * (CANDIDATES_PER_SQUEEZE - 1 - i) / 4)
}

/// A bounded tail of the pending segment (route 2, B2): up to `halves.len()` runtime halves of
/// which the first `len` bytes are absorbed, `len` a cell equal to one of `reachable`. It ends the
/// segment: nothing is appended after it before the squeeze or state read that hashes it.
#[derive(Clone)]
struct BoundedTail {
    halves: Vec<Felt>,
    len: TailLen,
}

/// How a bounded tail's live length is given.
#[derive(Clone)]
enum TailLen {
    /// A cell, one of `reachable` (B2a's one-hot, capped chain, selected final, zero tail).
    Cell { len: Felt, reachable: Vec<usize> },
    /// One of two byte counts by a boolean cell the caller binds (`long_len` iff `long = 1`):
    /// [`super::route2_sponge::two_case_hash_inner`].
    TwoCase {
        long: Felt,
        short_len: usize,
        long_len: usize,
        mutation: super::route2_sponge::TwoCaseMutation,
    },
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
    /// The segment's bounded tail, if any: its length is a cell, so `segment_len` counts only the
    /// fixed bytes before it.
    bounded: Option<BoundedTail>,
    /// Route 2 (D-ROUTE2-OPENINGS section 2): a boolean cell under which every field draw is
    /// LIVE. Where it is zero (a speculative body that is inert) each coordinate's chosen
    /// candidate is replaced by zero before the canonicity check, so an inactive two-miss is not a
    /// refusal; the inert body's draws are dead. `None`: every draw is live (today's emission).
    live: Option<Felt>,
    /// Route 2's front (D-ROUTE2-FRONT-S ruling B): the first segment continues the transcript's
    /// state after the block statement, held in these cells. A seeded segment is hashed by the
    /// cursor sponge from the seed ([`super::route2_sponge::CursorSponge::seeded`]); the seed is
    /// cleared at the first squeeze, as the native hasher is reset there.
    seed: Option<FrontSeed>,
}

/// A front seed and the test-only deviations of its sponge and of this replay's rules.
#[derive(Clone, Copy, Debug)]
struct FrontSeed {
    cells: super::route2_sponge::FrontSeedCells,
    // Read by the BLAKE3 cursor sponge only; the 160-bit suite's front resumes BLAKE2b.
    #[cfg_attr(feature = "blake2b-320", allow(dead_code))]
    sponge: super::route2_sponge::CursorMutation,
    rule: SeedRule,
}

/// A test-only deviation from the seeded replay's rules (each drops one; see the tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum SeedRule {
    Honest,
    /// The squeeze and the state read take the cursor path only for a conditional piece, as
    /// before the seed: a seeded segment of fixed appends is hashed from the IV.
    GateOnConditionalOnly,
    /// A bounded tail is accepted after the seed (it is hashed from the IV).
    AllowBoundedTail,
    /// `squeezed_halves` reads a seeded segment of one squeeze's length as a post-squeeze state.
    SqueezedHalvesWhileSeeded,
    /// The seed survives the first squeeze.
    KeepSeedAfterSqueeze,
}

impl TranscriptReplay {
    /// The replay state's structure, into a K / C key ([`super::kc_shape`]): what a fork's
    /// emission follows. The pending segment's appends (kind and length: constant bytes' values
    /// are literal lanes, packed by position alone), its byte length, the cursor (`out_pos`, an
    /// emit-time constant), whether a buffer is held and which of its unpacks are cached, and
    /// whether a bounded tail, a live cell or a front seed is set.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn kc_shape(&self, w: &mut super::kc_shape::KeyW) {
        w.usize(self.segment_len);
        w.usize(self.out_pos);
        w.usize(self.segment.len());
        for a in &self.segment {
            match a {
                Append::Const(bytes) => {
                    w.tag(0);
                    w.usize(bytes.len());
                }
                Append::Bytes { halves } => {
                    w.tag(1);
                    w.usize(halves.len());
                }
                Append::Cond { halves, .. } => {
                    w.tag(2);
                    w.usize(halves.len());
                }
            }
        }
        match &self.buf {
            None => w.bool(false),
            Some(sb) => {
                w.bool(true);
                for lane in &sb.lanes {
                    w.bool(lane.is_some());
                }
            }
        }
        w.bool(self.bounded.is_some());
        w.bool(self.live.is_some());
        w.bool(self.seed.is_some());
    }

    /// Review R-KCREPLAY-RO N1: whether the state holds a plan value its K / C key
    /// ([`Self::kc_shape`]) reduces to a length or a flag: constant or conditional bytes pending
    /// in the segment, a bounded tail, a live cell or a front seed. The K / C admission refuses
    /// such a fork entry, so the key's tag 9 is complete by construction.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn kc_holds_values(&self) -> bool {
        self.segment
            .iter()
            .any(|a| matches!(a, Append::Const(_) | Append::Cond { .. }))
            || self.bounded.is_some()
            || self.live.is_some()
            || self.seed.is_some()
    }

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
            bounded: None,
            live: None,
            seed: None,
        };
        t.append_const_bytes(seed);
        t
    }

    /// Route 2's front: the transcript resumed from the front seed's cells (the state after the
    /// block statement), nothing appended yet. The first segment is hashed by
    /// [`super::route2_sponge::CursorSponge::seeded`] whatever is appended to it; the caller binds
    /// the cells (the descriptor's FRONT record).
    pub(crate) fn seeded(cells: super::route2_sponge::FrontSeedCells) -> Self {
        Self::seeded_with(
            cells,
            super::route2_sponge::CursorMutation::Honest,
            SeedRule::Honest,
        )
    }

    pub(crate) fn seeded_with(
        cells: super::route2_sponge::FrontSeedCells,
        sponge: super::route2_sponge::CursorMutation,
        rule: SeedRule,
    ) -> Self {
        Self {
            segment: Vec::new(),
            segment_len: 0,
            buf: None,
            out_pos: SQUEEZE_LEN,
            bounded: None,
            live: None,
            seed: Some(FrontSeed {
                cells,
                sponge,
                rule,
            }),
        }
    }

    /// Whether the pending segment is hashed at a runtime cursor: it continues a front seed or
    /// holds a conditional piece.
    fn at_cursor(&self) -> bool {
        let seeded = self
            .seed
            .is_some_and(|s| s.rule != SeedRule::GateOnConditionalOnly);
        seeded || self.has_conditional()
    }

    /// A bounded tail hashes the segment from the IV: refuse it after a front seed (an append
    /// after a runtime cursor's bounded tail is not built).
    fn assert_no_seed(&self) {
        assert!(
            self.seed
                .is_none_or(|s| s.rule == SeedRule::AllowBoundedTail),
            "a bounded tail after a front seed is not built"
        );
    }

    /// Append four little-endian bytes per half at a four-byte cursor boundary. Use
    /// [`Self::append_halves_misaligned`] to splice across that boundary.
    pub fn append_halves(&mut self, halves: &[Felt]) {
        self.assert_no_bounded_tail();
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
        let halves = edsl::node_halves(b, cells);
        self.append_halves(&halves);
    }

    /// [`Self::append_root_cells`] where the cursor is not 4-byte aligned — the
    /// statement leg's position.
    pub fn append_root_cells_misaligned(&mut self, b: &mut LfmBuilder, cells: &[Cell]) {
        let halves = edsl::node_halves(b, cells);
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

    /// Absorb the `EXT_DEGREE` coordinates in order 0, 1, .. as one host call. Each streams
    /// eight big-endian bytes.
    pub fn append_ext(&mut self, b: &mut LfmBuilder, coords: [Felt; EXT_DEGREE]) {
        for c in coords {
            self.append_felt(b, c);
        }
    }

    /// Queue constant bytes at any cursor. On the byte arm pack the whole segment at squeeze time,
    /// so a constant tail can share a half with the next append. Use the misaligned append for
    /// runtime halves that straddle this boundary.
    pub fn append_const_bytes(&mut self, bytes: &[u8]) {
        self.assert_no_bounded_tail();
        self.segment.push(Append::Const(bytes.to_vec()));
        self.segment_len += bytes.len();
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// A bounded tail ends its segment: an append after it would sit at a runtime cursor, which
    /// needs the carried pending bytes and true length (not built).
    fn assert_no_bounded_tail(&self) {
        assert!(
            self.bounded.is_none(),
            "nothing is appended after a bounded tail before the segment is hashed"
        );
    }

    /// Route 2, B2: absorb the first `L` bytes of `halves` (four a half, little-endian), `L` the
    /// cell `len`, one of `reachable` (distinct byte counts, each within `halves`). The tail ends
    /// the segment: the next squeeze or state read hashes the fixed bytes before it followed by
    /// exactly `L` live bytes ([`super::route2_sponge::bounded_hash_inner`]), refusing a length
    /// outside the set and a nonzero byte of the final block past `L`. The cell `len` must be bound
    /// by the caller.
    pub fn append_bounded_halves(&mut self, halves: &[Felt], len: Felt, reachable: &[usize]) {
        self.assert_no_bounded_tail();
        self.assert_no_seed();
        self.assert_appendable();
        assert!(
            !self.has_conditional(),
            "a bounded tail after a conditional piece is not built"
        );
        assert!(
            reachable
                .iter()
                .all(|&l| l <= BYTES_PER_HALF * halves.len()),
            "every reachable length fits the tail's halves"
        );
        self.bounded = Some(BoundedTail {
            halves: halves.to_vec(),
            len: TailLen::Cell {
                len,
                reachable: reachable.to_vec(),
            },
        });
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Route-2 cost lever B: absorb the first `short_len` or `long_len` bytes of `halves` (whole
    /// halves), the long count iff the boolean cell `long` is one. The caller holds `long` boolean
    /// and binds it. Like [`Self::append_bounded_halves`] it ends the segment; the next squeeze or
    /// state read hashes the fixed bytes before it and the tail through
    /// [`super::route2_sponge::two_case_hash_inner`] (shared blocks once, each arm's final block
    /// with constant zeros past its length, digests selected by `long`).
    pub(crate) fn append_two_case_halves(
        &mut self,
        halves: &[Felt],
        long: Felt,
        short_len: usize,
        long_len: usize,
        mutation: super::route2_sponge::TwoCaseMutation,
    ) {
        self.assert_no_bounded_tail();
        self.assert_no_seed();
        self.assert_appendable();
        assert!(
            !self.has_conditional(),
            "a bounded tail after a conditional piece is not built"
        );
        assert!(
            short_len < long_len && long_len <= BYTES_PER_HALF * halves.len(),
            "two lengths within the tail's halves"
        );
        self.bounded = Some(BoundedTail {
            halves: halves.to_vec(),
            len: TailLen::TwoCase {
                long,
                short_len,
                long_len,
                mutation,
            },
        });
        if mutation != super::route2_sponge::TwoCaseMutation::KeepBufferedCandidatesOnAbsorb {
            self.out_pos = SQUEEZE_LEN;
            self.buf = None;
        }
    }

    /// Route 2, B2c: absorb `halves` only if `present` (a cell, held boolean by the hash) is one.
    /// The segment is then hashed at a runtime cursor ([`super::route2_sponge::CursorSponge`]):
    /// every piece before and after stays in its own cells, so a consumer reads what the sponge
    /// hashed. Fixed appends around it must keep the segment on whole halves. The caller binds
    /// `present` (the descriptor's presence cell).
    pub fn append_halves_if(&mut self, present: Felt, halves: &[Felt]) {
        self.assert_no_bounded_tail();
        self.assert_appendable();
        self.segment.push(Append::Cond {
            halves: halves.to_vec(),
            present,
        });
        self.segment_len += BYTES_PER_HALF * halves.len();
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Whether the pending segment holds a conditional piece.
    fn has_conditional(&self) -> bool {
        self.segment
            .iter()
            .any(|a| matches!(a, Append::Cond { .. }))
    }

    #[cfg(not(feature = "blake2b-320"))]
    /// The pending segment through the runtime-cursor sponge: fixed runs packed as today (each a
    /// whole number of halves), conditional pieces absorbed where present.
    fn cursor_hash(
        &self,
        b: &mut LfmBuilder,
        want_rev: bool,
    ) -> (edsl::WrapDigest, Option<[Cell; 2]>) {
        if cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) {
            panic!("route 2's runtime-cursor and bounded-tail sponges hash BLAKE3 only");
        }
        use super::route2_sponge::{CursorSponge, Flag};
        let mut sponge = match self.seed {
            Some(seed) if self.at_cursor() => {
                CursorSponge::seeded_with_mutation(b, &seed.cells, seed.sponge)
            }
            _ => CursorSponge::new(b),
        };
        let mut run: Vec<SegPiece> = Vec::new();
        let flush = |b: &mut LfmBuilder, run: &mut Vec<SegPiece>, sponge: &mut CursorSponge| {
            if run.is_empty() {
                return;
            }
            let bytes: usize = run
                .iter()
                .map(|p| match p {
                    SegPiece::Const(c) => c.len(),
                    SegPiece::Halves(h) => BYTES_PER_HALF * h.len(),
                })
                .sum();
            assert_eq!(
                bytes % BYTES_PER_HALF,
                0,
                "a fixed run beside a conditional piece is whole halves"
            );
            let halves = pack_pieces(run, b);
            sponge.absorb(b, &halves, Flag::Const(true));
            run.clear();
        };
        for append in &self.segment {
            match append {
                Append::Cond { halves, present } => {
                    flush(b, &mut run, &mut sponge);
                    sponge.absorb(b, halves, Flag::Cell(*present));
                }
                other => other.push_pieces(&mut run),
            }
        }
        flush(b, &mut run, &mut sponge);
        sponge.finish(b, want_rev)
    }

    /// The bounded segment's digest: the fixed prefix's packed halves, then the tail's, hashed at
    /// the tail's length (a cell over its reachable set, or one of two counts by a bit).
    /// Under BLAKE2b ([`super::route2_b2::b2_bounded_hash`], the data-counter head): one final
    /// compression at the segment's length; the two-case tail is the bounded one over its two
    /// lengths (`len = short + long·(long_len − short_len)`, `long` boolean by the caller). The
    /// third value is the squeeze's carried tail word under `blake2b-320`.
    #[allow(clippy::type_complexity)]
    fn tail_hash(
        &self,
        b: &mut LfmBuilder,
        tail: &BoundedTail,
        want_rev: bool,
    ) -> (edsl::WrapDigest, Option<[Cell; DIGEST_WORDS]>, Option<Cell>) {
        let mut stream = self.pack_segment(b);
        debug_assert_eq!(BYTES_PER_HALF * stream.len(), self.segment_len);
        stream.extend_from_slice(&tail.halves);
        if cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) {
            let fixed = b.felt_const(FE::from(self.segment_len as u64));
            let (len, reachable) = match &tail.len {
                TailLen::Cell { len, reachable } => (*len, reachable.clone()),
                TailLen::TwoCase {
                    long,
                    short_len,
                    long_len,
                    ..
                } => {
                    let short = b.felt_const(FE::from(*short_len as u64));
                    let step = b.felt_const(FE::from((long_len - short_len) as u64));
                    (b.mul_add(*long, step, short), vec![*short_len, *long_len])
                }
            };
            let len = b.add(fixed, len);
            let reachable: Vec<usize> = reachable.iter().map(|l| self.segment_len + l).collect();
            // The stream holds whole blocks up to the longest case and none past it.
            let max_blocks = reachable
                .iter()
                .map(|l| l.div_ceil(128).max(1))
                .max()
                .expect("a reachable length");
            stream.truncate(max_blocks * 128 / BYTES_PER_HALF);
            let o = super::route2_b2::b2_bounded_hash(b, &stream, len, &reachable, want_rev);
            return (edsl::b2_digest32(&o), o.rev, o.tail);
        }
        let (d, rev) = match &tail.len {
            TailLen::Cell { len, reachable } => {
                let fixed = b.felt_const(FE::from(self.segment_len as u64));
                let len = b.add(fixed, *len);
                let reachable: Vec<usize> =
                    reachable.iter().map(|l| self.segment_len + l).collect();
                super::route2_sponge::bounded_hash_inner(
                    b,
                    &stream,
                    len,
                    &reachable,
                    want_rev,
                    super::route2_sponge::Mutation::Honest,
                )
            }
            TailLen::TwoCase {
                long,
                short_len,
                long_len,
                mutation,
            } => super::route2_sponge::two_case_hash_inner(
                b,
                &stream,
                *long,
                self.segment_len + short_len,
                self.segment_len + long_len,
                want_rev,
                *mutation,
            ),
        };
        (d, rev, None)
    }

    /// Under `blake2b-320`: the pending segment through the BLAKE2b-320 cursor sponge
    /// ([`super::route2_sponge::B2CursorSponge`]), resumed from the front seed when seeded: fixed
    /// runs packed (whole halves), conditional pieces where present. The final compression's
    /// output (`h'`, its tail word, the reversed digest). A bounded tail is [`Self::tail_hash`]'s.
    #[cfg(feature = "blake2b-320")]
    fn b2_segment(&self, b: &mut LfmBuilder, want_rev: bool) -> super::builder::B2Out {
        use super::route2_sponge::{B2CursorSponge, Flag};
        let mut sponge = match self.seed {
            Some(seed) if self.at_cursor() => B2CursorSponge::seeded(b, &seed.cells),
            _ => B2CursorSponge::new(b),
        };
        let mut run: Vec<SegPiece> = Vec::new();
        let flush = |b: &mut LfmBuilder, run: &mut Vec<SegPiece>, sponge: &mut B2CursorSponge| {
            if run.is_empty() {
                return;
            }
            let bytes: usize = run
                .iter()
                .map(|p| match p {
                    SegPiece::Const(c) => c.len(),
                    SegPiece::Halves(h) => BYTES_PER_HALF * h.len(),
                })
                .sum();
            assert_eq!(
                bytes % BYTES_PER_HALF,
                0,
                "a fixed run beside a conditional piece or a tail is whole halves"
            );
            let halves = pack_pieces(run, b);
            sponge.absorb(b, &halves, Flag::Const(true));
            run.clear();
        };
        for append in &self.segment {
            match append {
                Append::Cond { halves, present } => {
                    flush(b, &mut run, &mut sponge);
                    sponge.absorb(b, halves, Flag::Cell(*present));
                }
                other => other.push_pieces(&mut run),
            }
        }
        flush(b, &mut run, &mut sponge);
        sponge.finish(b, want_rev)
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
        self.assert_no_bounded_tail();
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
        #[cfg(feature = "blake2b-320")]
        let (plain, rev, carry) = match self.bounded.take() {
            Some(tail) => {
                let (d, rev, carry) = self.tail_hash(b, &tail, true);
                (d, rev.expect("requested"), carry)
            }
            None if self.at_cursor() => {
                let o = self.b2_segment(b, true);
                (edsl::b2_digest32(&o), o.rev.expect("requested"), o.tail)
            }
            None => {
                let packed = self.pack_segment(b);
                edsl::wrap_squeeze(b, &packed, self.segment_len)
            }
        };
        #[cfg(not(feature = "blake2b-320"))]
        let (plain, rev, carry) = match self.bounded.take() {
            None if self.at_cursor() => {
                let (d, rev) = self.cursor_hash(b, true);
                (d, rev.expect("requested"), None)
            }
            Some(tail) => {
                let (d, rev, carry) = self.tail_hash(b, &tail, true);
                (d, rev.expect("requested"), carry)
            }
            None => {
                let packed = self.pack_segment(b);
                edsl::wrap_squeeze(b, &packed, self.segment_len)
            }
        };
        // The transcript absorbs the reversed bytes into a freshly reset hasher,
        // so they are the WHOLE of the next segment, not a suffix of this one.
        // Under `blake2b-320` the sponge first re-absorbs the digest's last 8 bytes
        // (`Blake2b320Sponge`): the tail word's two lanes open the next segment.
        let mut halves = Vec::with_capacity(SQUEEZE_HALVES + 2);
        let mut len = SQUEEZE_LEN;
        if let Some(tail) = carry {
            let lanes = b.unpack(tail);
            halves.extend_from_slice(&lanes[..2]);
            len += 8;
        }
        for w in rev {
            halves.extend_from_slice(&b.unpack(w));
        }
        assert_eq!(
            len, POST_SQUEEZE_LEN,
            "a squeeze leaves the build's post-squeeze segment (the carry iff blake2b-320)"
        );
        self.segment = vec![Append::Bytes { halves }];
        self.segment_len = len;
        // The native hasher is reset at the squeeze: the next segment does not continue the seed.
        if self
            .seed
            .is_some_and(|s| s.rule != SeedRule::KeepSeedAfterSqueeze)
        {
            self.seed = None;
        }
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
        felt_of_candidates_live(b, &candidates, self.live)
    }

    /// Draw an extension element in the host's coordinate order 0, 1, .. (`from_fn` calls in
    /// index order).
    pub fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
        let coords: [Felt; EXT_DEGREE] = core::array::from_fn(|_| self.sample_felt(b));
        b.pack_ext(coords)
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
        if let Some(tail) = self.bounded.clone() {
            return self.tail_hash(b, &tail, false).0;
        }
        #[cfg(feature = "blake2b-320")]
        if self.at_cursor() {
            return edsl::b2_digest32(&self.b2_segment(b, false));
        }
        #[cfg(not(feature = "blake2b-320"))]
        if self.at_cursor() {
            return self.cursor_hash(b, false).0;
        }
        let packed = self.pack_segment(b);
        edsl::wrap_hash_bytes(b, &packed, self.segment_len)
    }

    /// [`Self::state`] at the node width ([`edsl::wrap_hash_bytes_wide`]): the binding state a
    /// statement publishes. 40 bytes under `blake2b-320`, [`Self::state`] otherwise.
    pub fn state_wide(&mut self, b: &mut LfmBuilder) -> edsl::WrapDigest {
        #[cfg(feature = "blake2b-320")]
        if let Some(tail) = self.bounded.clone() {
            let (d, _, carry) = self.tail_hash(b, &tail, false);
            let carry = carry.expect("a 40-byte squeeze's tail word");
            return edsl::WrapDigest::from_cells(&[d.cells()[0], d.cells()[1], carry]);
        }
        #[cfg(feature = "blake2b-320")]
        if self.at_cursor() {
            return edsl::b2_digest(&self.b2_segment(b, false));
        }
        assert!(
            self.bounded.is_none() && !self.at_cursor(),
            "a wide state read over a bounded tail or a runtime cursor is not built"
        );
        let packed = self.pack_segment(b);
        edsl::wrap_hash_bytes_wide(b, &packed, self.segment_len)
    }

    /// The [`POST_SQUEEZE_HALVES`] halves of the segment when it is exactly what a squeeze leaves
    /// (the post-squeeze state: the carried two under `blake2b-320`, then the reversed digest's
    /// eight); `None` otherwise. With [`Self::from_squeezed_halves`] a counted routine carries the
    /// sponge between rounds as these cells.
    pub fn squeezed_halves(&self) -> Option<Vec<Felt>> {
        if self.bounded.is_some() {
            return None;
        }
        // A seeded segment continues the statement's state: never a post-squeeze one.
        if self
            .seed
            .is_some_and(|s| s.rule != SeedRule::SqueezedHalvesWhileSeeded)
        {
            return None;
        }
        match self.segment.as_slice() {
            [Append::Bytes { halves }]
                if self.segment_len == POST_SQUEEZE_LEN && halves.len() == POST_SQUEEZE_HALVES =>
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
        assert_eq!(halves.len(), POST_SQUEEZE_HALVES, "one squeeze's halves");
        Self {
            segment: vec![Append::Bytes { halves }],
            segment_len: POST_SQUEEZE_LEN,
            buf: None,
            out_pos: SQUEEZE_LEN,
            bounded: None,
            live: None,
            seed: None,
        }
    }

    /// The whole post-squeeze replay state ([`SqueezedState`]): the segment's
    /// [`POST_SQUEEZE_HALVES`] halves (its true length [`POST_SQUEEZE_LEN`]), the output buffer's
    /// plain digest and the candidate cursor. `None` unless the segment is exactly what a squeeze
    /// leaves.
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
        assert_eq!(
            state.halves.len(),
            POST_SQUEEZE_HALVES,
            "one squeeze's halves"
        );
        assert!(
            state.buf.is_some() || state.out_pos == SQUEEZE_LEN,
            "a cursor inside the buffer needs the buffer"
        );
        Self {
            segment: vec![Append::Bytes {
                halves: state.halves,
            }],
            segment_len: POST_SQUEEZE_LEN,
            buf: state.buf.map(|words| SqueezeBuf {
                words,
                lanes: [None; DIGEST_WORDS],
            }),
            out_pos: state.out_pos,
            bounded: None,
            live: None,
            seed: None,
        }
    }

    /// [`half_read_word`] at the next candidate.
    fn half_read_word(&self) -> Option<usize> {
        half_read_word(self.out_pos)
    }

    /// The whole state of a transcript standing just after a draw ([`DrawnState`]); `None` anywhere
    /// else, and under a live cell, which a resumed transcript would not hold.
    pub(crate) fn drawn_state(&self) -> Option<DrawnState> {
        if self.live.is_some() {
            return None;
        }
        let state = self.squeezed_state()?;
        let lanes = match (self.half_read_word(), &self.buf) {
            (Some(w), Some(buf)) => Some(buf.lanes[w]?),
            _ => None,
        };
        Some(DrawnState { state, lanes })
    }

    /// Resume replay at a [`DrawnState`].
    pub(crate) fn from_drawn_state(s: DrawnState) -> Self {
        let mut t = Self::from_squeezed_state(s.state);
        if let (Some(w), Some(buf)) = (t.half_read_word(), &mut t.buf) {
            assert!(s.lanes.is_some(), "a half-read word carries its lanes");
            buf.lanes[w] = s.lanes;
        } else {
            assert!(s.lanes.is_none(), "lanes of no half-read word");
        }
        t
    }

    /// Mark every later field draw live under `live` (a boolean cell), or always (`None`): see
    /// the field's doc. Route 2's inert-capable bodies set it for their own draws only.
    pub(crate) fn set_live(&mut self, live: Option<Felt>) {
        self.live = live;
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
/// comparison. The value-blind body's ([`kc_body::tr::assert_canonical`]).
pub fn assert_canonical(b: &mut LfmBuilder, c: Candidate) {
    kc_body::tr::assert_canonical(b, c)
}

/// Select the first in-range candidate in the fixed draw group. If all miss, return the last
/// candidate to [`assert_canonical`] so the machine rejects a group the host would redraw.
pub fn felt_of_candidates(b: &mut LfmBuilder, candidates: &[Candidate]) -> Felt {
    felt_of_candidates_live(b, candidates, None)
}

/// [`felt_of_candidates`] under a liveness cell: where `live` is zero the chosen candidate is
/// replaced by the zero candidate before [`assert_canonical`] (two `Select` rows), so an
/// inactive draw has an execution whatever its candidates; where it is one (or `None`) the
/// selection and its refusal are the native ones ([`kc_body::tr::felt_of_candidates_live`]).
pub fn felt_of_candidates_live(
    b: &mut LfmBuilder,
    candidates: &[Candidate],
    live: Option<Felt>,
) -> Felt {
    kc_body::tr::felt_of_candidates_live(b, candidates, live)
}

/// Recombine after [`assert_canonical`]. Without the bound the integer can wrap in the field, for
/// example `p` becomes zero ([`kc_body::tr::candidate_to_felt`]).
pub fn candidate_to_felt(b: &mut LfmBuilder, c: Candidate) -> Felt {
    kc_body::tr::candidate_to_felt(b, c)
}

/// Split at a byte boundary with disjoint weighted sums of canonical bits. Keep recomposition:
/// `BitDec` allows values up to `p − 1`, so only equality to the two pieces proves that the input
/// fits four bytes ([`kc_body::tr::split_half`]).
pub fn split_half(b: &mut LfmBuilder, d: Felt, k: usize) -> (Felt, Felt) {
    kc_body::tr::split_half(b, d, k)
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

/// Union bound for a one-candidate schedule. Count `EXT_DEGREE` base draws per extension challenge
/// (three on the cubic, four under `ext4`).
pub fn reject_probability_per_proof(base_draws: usize) -> f64 {
    base_draws as f64 * reject_probability_per_candidate()
}

/// Pack at the byte cursor. Aligned runtime halves pass through without instructions and unaligned
/// halves are spliced ([`kc_body::tr::pack_pieces`]: constant bytes cross as opaque literal bytes).
fn pack_pieces(pieces: &[SegPiece], b: &mut LfmBuilder) -> Vec<Felt> {
    use kc_body::tr::Piece;
    kc_body::tr::pack_pieces(
        b,
        pieces.iter().map(|piece| match piece {
            SegPiece::Const(bytes) => Piece::Const(&bytes[..]),
            SegPiece::Halves(halves) => Piece::Halves(&halves[..]),
        }),
    )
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
/// this is the host's integer comparison ([`kc_body::tr::candidate_out_of_range`]).
pub fn candidate_out_of_range(b: &mut LfmBuilder, c: Candidate) -> Bit {
    kc_body::tr::candidate_out_of_range(b, c)
}

/// The pre-port packer and draw helpers, kept as the stage-2 test oracle.
#[cfg(test)]
#[allow(dead_code)]
mod legacy_tr {
    use super::super::builder::{Bit, Felt, LfmBuilder};
    use super::{BYTES_PER_HALF, Candidate, HI_MAX, SegPiece};
    use crate::tables::types::FE;

    /// Require a canonical candidate. For `u32` halves, `hi·2^32 + lo ≥ p` iff `hi` is maximal and `lo`
    /// is nonzero. `LFM_BALU` enforces `B·OUT = A`, so dividing `lo` by the gap from maximal `hi`
    /// forces `lo = 0` exactly when the gap vanishes.
    ///
    /// The hash chip supplies the half bounds through byte recomposition: BITWISE for the wide
    /// BLAKE3 chip, and feed-forward XOR for the lean head. Selection preserves that bound. A hinted half
    /// needs its own check at the consumer, or the field predicate need not represent the integer
    /// comparison.
    pub(super) fn assert_canonical(b: &mut LfmBuilder, c: Candidate) {
        let hi_max = b.felt_const(FE::from(HI_MAX));
        let g = b.sub(hi_max, c.hi);
        let _ = b.div(c.lo, g);
    }

    /// Select the first in-range candidate in the fixed draw group. If all miss, return the last
    /// candidate to [`assert_canonical`] so the machine rejects a group the host would redraw.
    pub(super) fn felt_of_candidates(b: &mut LfmBuilder, candidates: &[Candidate]) -> Felt {
        felt_of_candidates_live(b, candidates, None)
    }

    /// [`felt_of_candidates`] under a liveness cell: where `live` is zero the chosen candidate is
    /// replaced by the zero candidate before [`assert_canonical`] (two `Select` rows), so an
    /// inactive draw has an execution whatever its candidates; where it is one (or `None`) the
    /// selection and its refusal are the native ones.
    pub(super) fn felt_of_candidates_live(
        b: &mut LfmBuilder,
        candidates: &[Candidate],
        live: Option<Felt>,
    ) -> Felt {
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
        if let Some(live) = live {
            let zero = b.felt_const(FE::zero());
            let bit = Bit(live.addr());
            let (lo, _) = b.select(bit, zero.as_cell(), chosen.lo.as_cell());
            let (hi, _) = b.select(bit, zero.as_cell(), chosen.hi.as_cell());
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
    pub(super) fn candidate_to_felt(b: &mut LfmBuilder, c: Candidate) -> Felt {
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
                // Census (test-only mark): a byte's rows are one body, whatever the run's length.
                let _s = super::super::builder::census_hook::Scope::new("pack_byte");
                match core::mem::replace(&mut self.partial, Partial::Const(Vec::new())) {
                    Partial::Const(mut v) => {
                        v.push(byte);
                        if v.len() == BYTES_PER_HALF {
                            // A label's bytes differ per instance (a group's index): a fresh row
                            // under the uniform literal form, so the count does not hang on the pool.
                            let c = b.felt_lit(FE::from(le_value(&v)));
                            self.out.push(c);
                            v.clear();
                        }
                        self.partial = Partial::Const(v);
                    }
                    Partial::Mixed(m, filled) => {
                        // The byte lands above what is already there, and the high
                        // bytes are zero, so `add` is exactly an or.
                        // A statement byte: a literal slot under the uniform literal form.
                        let w = b.felt_lit(FE::from(u64::from(byte) << (8 * filled)));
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
                    let base = b.felt_lit(FE::from(le_value(&c)));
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
                    let c = b.felt_lit(FE::from(le_value(&v)));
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
    pub(super) fn split_half(b: &mut LfmBuilder, d: Felt, k: usize) -> (Felt, Felt) {
        assert!(
            (1..BYTES_PER_HALF).contains(&k),
            "split_half: k must be in 1..4, got {k}"
        );
        let bits = b.bit_dec(d, 8 * BYTES_PER_HALF);
        let lo = legacy_bits_to_felt(b, &bits[..8 * k]);
        let hi = legacy_bits_to_felt(b, &bits[8 * k..]);
        let shift = b.felt_const(FE::from(1u64 << (8 * k)));
        let recomposed = b.mul_add(hi, shift, lo);
        b.assert_eq(d, recomposed);
        (lo, hi)
    }

    /// Pack at the byte cursor. Aligned runtime halves pass through without instructions and unaligned
    /// halves are spliced.
    pub(super) fn pack_pieces(pieces: &[SegPiece], b: &mut LfmBuilder) -> Vec<Felt> {
        let mut p = Packer {
            out: Vec::new(),
            partial: Partial::Const(Vec::new()),
        };
        for piece in pieces {
            let _s = super::super::builder::census_hook::Scope::new("pack_piece");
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

    /// Return the reject bit for two `u32` halves. [`edsl::is_nonzero`] detects a zero gap from maximal
    /// `hi`, then tests `lo` masked by that equality. With the half bounds from [`assert_canonical`],
    /// this is the host's integer comparison.
    pub(super) fn candidate_out_of_range(b: &mut LfmBuilder, c: Candidate) -> Bit {
        let hi_max = b.felt_const(FE::from(HI_MAX));
        let one = b.felt_const(FE::one());
        let g = b.sub(hi_max, c.hi);
        let hi_not_max = legacy_is_nonzero(b, g);
        let hi_is_max = b.sub(one, hi_not_max.as_felt());
        let witness = b.mul(hi_is_max, c.lo);
        legacy_is_nonzero(b, witness)
    }

    fn legacy_is_nonzero(b: &mut LfmBuilder, x: Felt) -> Bit {
        let s = b.mul(x, x);
        let q = b.div(x, s);
        Bit(b.mul(x, q).0)
    }

    fn legacy_bits_to_felt(b: &mut LfmBuilder, bits: &[Bit]) -> Felt {
        let two = b.felt_const(FE::from(2u64));
        let mut iter = bits.iter().rev();
        let mut acc = iter.next().expect("at least one bit").as_felt();
        for bit in iter {
            acc = b.mul_add(acc, two, bit.as_felt());
        }
        acc
    }
}

#[cfg(test)]
mod kc_port_tests {
    use super::super::builder::census_hook;
    use super::*;

    fn halves(b: &mut LfmBuilder, n: usize, base: u64) -> Vec<Felt> {
        (0..n)
            .map(|i| b.felt_lit(FE::from(base + i as u64)))
            .collect()
    }

    /// Review R-KCREPLAY-RO N1: a fork entry holding constant or conditional bytes, a live cell
    /// or a seed holds plan values its K / C key reduces to a length or a flag (the admission
    /// refuses it); runtime halves after a squeeze are ports and pass.
    #[test]
    fn kc_entry_values_are_flagged() {
        let mut b = LfmBuilder::new();
        let h = halves(&mut b, POST_SQUEEZE_HALVES, 1);
        let mut t = TranscriptReplay::from_squeezed_halves(h.clone());
        assert!(!t.kc_holds_values(), "a squeezed state");
        t.append_halves(&h[..2]);
        assert!(!t.kc_holds_values(), "runtime halves");
        let one = b.felt_lit(FE::from(1u64));
        let mut c = t.clone();
        c.append_const_bytes(&[1, 2, 3, 4]);
        assert!(c.kc_holds_values(), "constant bytes");
        let mut c = t.clone();
        c.append_halves_if(one, &h[..1]);
        assert!(c.kc_holds_values(), "conditional halves");
        let mut c = t.clone();
        c.set_live(Some(one));
        assert!(c.kc_holds_values(), "a live cell");
        assert!(
            TranscriptReplay::new(b"seed").kc_holds_values(),
            "a seed's bytes"
        );
    }

    /// A lean BLAKE3 builder over runtime halves, its transcript just after an absorb and `n`
    /// one-candidate draws (a query index each).
    fn after_draws(n: usize) -> (LfmBuilder, TranscriptReplay) {
        let mut b = LfmBuilder::new().with_b3_lean(true);
        let h = halves(&mut b, POST_SQUEEZE_HALVES + 4, 1);
        let mut t = TranscriptReplay::from_squeezed_halves(h[..POST_SQUEEZE_HALVES].to_vec());
        t.append_halves(&h[POST_SQUEEZE_HALVES..]);
        for _ in 0..n {
            let _ = t.next_candidate(&mut b);
        }
        (b, t)
    }

    /// What a transcript emits next: a draw, then an absorb and a draw.
    fn next_rows(b: &mut LfmBuilder, mut t: TranscriptReplay) -> String {
        let i = b.instrs().len();
        let e = t.sample_ext(b);
        t.append_ext(b, [Felt(e.addr()); EXT_DEGREE]);
        let _ = t.sample_ext(b);
        format!("{:?}", &b.instrs()[i..])
    }

    /// ★ A transcript resumed from its state just after a draw ([`DrawnState`]) emits what the one
    /// it was taken from would, at every cursor of the buffer; without the half-read word's lanes it
    /// unpacks that word again (one row more), at exactly the cursors that leave a word half read.
    #[test]
    fn a_resumed_transcript_emits_what_the_live_one_would() {
        let mut half_read = 0;
        for n in 1..=2 * CANDIDATES_PER_SQUEEZE + 1 {
            let (mut b, t) = after_draws(n);
            let live = next_rows(&mut b, t);
            let (mut b, t) = after_draws(n);
            let state = t.drawn_state().expect("just after a draw");
            let held = state.lanes.is_some();
            let resumed = next_rows(&mut b, TranscriptReplay::from_drawn_state(state));
            assert_eq!(resumed, live, "{n} draws");
            let (mut b, t) = after_draws(n);
            let state = t.squeezed_state().expect("just after a draw");
            let without = next_rows(&mut b, TranscriptReplay::from_squeezed_state(state));
            assert_eq!(without == live, !held, "{n} draws");
            let unpacks = |rows: &str| rows.matches("Unpack {").count();
            assert_eq!(unpacks(&without), unpacks(&live) + usize::from(held));
            assert_eq!(held, n % 2 == 1, "{n} draws");
            half_read += usize::from(held);
        }
        assert!(half_read > 0);
    }

    /// A state whose lanes and cursor disagree is refused when it is resumed: a half-read word
    /// without its lanes, lanes where no word is half read. A transcript not just after a draw, or
    /// under a live cell, has no such state.
    #[test]
    fn a_drawn_state_whose_lanes_do_not_fit_its_cursor_is_refused() {
        let state = |n: usize| after_draws(n).1.drawn_state().expect("just after a draw");
        let refused = |s: DrawnState| {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                TranscriptReplay::from_drawn_state(s)
            }));
            *r.err()
                .expect("refused")
                .downcast::<&str>()
                .expect("a name")
        };
        let mut s = state(1);
        let lanes = s.lanes.take();
        assert_eq!(refused(s), "a half-read word carries its lanes");
        let mut s = state(2);
        s.lanes = lanes;
        assert_eq!(refused(s), "lanes of no half-read word");
        let (mut b, mut t) = after_draws(1);
        let one = b.felt_lit(FE::from(1u64));
        t.set_live(Some(one));
        assert!(t.drawn_state().is_none(), "a live cell");
        let (_, t) = after_draws(0);
        assert!(t.drawn_state().is_none(), "an absorb pending");
    }

    /// The ported packer and draw helpers are the pre-port ones instruction for instruction and
    /// scope mark for scope mark: constant runs of every length and alignment, aligned and
    /// spliced halves, a trailing partial half; one to three candidates with and without a
    /// liveness cell; a split at each byte; on interned and uniform builders, open and closed.
    #[test]
    fn ported_packer_and_draws_match_the_legacy_ones() {
        for (uniform, closed) in [(false, false), (true, false), (true, true)] {
            let run = |legacy: bool| {
                census_hook::ON.with(|o| o.set(true));
                census_hook::N.with(|n| n.set(0));
                census_hook::MARKS.with(|m| m.borrow_mut().clear());
                let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                b.intern_release(&[super::super::word::base_word(FE::from(HI_MAX))]);
                if closed {
                    b.close_pool();
                }
                let h = halves(&mut b, 6, 1000);
                let layouts: Vec<Vec<SegPiece>> = vec![
                    vec![SegPiece::Halves(h[..2].to_vec())],
                    vec![SegPiece::Const(vec![1, 2, 3, 4, 5])],
                    vec![
                        SegPiece::Const(vec![7]),
                        SegPiece::Halves(h[..3].to_vec()),
                        SegPiece::Const(vec![8, 9]),
                    ],
                    vec![
                        SegPiece::Const(vec![1, 2, 3]),
                        SegPiece::Halves(h[2..4].to_vec()),
                        SegPiece::Const(vec![4, 5, 6, 7, 8, 9, 10]),
                        SegPiece::Halves(h[4..].to_vec()),
                    ],
                    vec![
                        SegPiece::Const(vec![1, 2]),
                        SegPiece::Halves(h[..1].to_vec()),
                    ],
                ];
                for pieces in &layouts {
                    let _ = if legacy {
                        legacy_tr::pack_pieces(pieces, &mut b)
                    } else {
                        pack_pieces(pieces, &mut b)
                    };
                }
                let c: Vec<Candidate> = (0..3)
                    .map(|i| Candidate {
                        lo: h[2 * i],
                        hi: h[2 * i + 1],
                    })
                    .collect();
                for n in 1..=3 {
                    for live in [None, Some(h[5])] {
                        let _ = if legacy {
                            legacy_tr::felt_of_candidates_live(&mut b, &c[..n], live)
                        } else {
                            felt_of_candidates_live(&mut b, &c[..n], live)
                        };
                    }
                }
                for (k, &hk) in h.iter().enumerate().take(4).skip(1) {
                    let _ = if legacy {
                        legacy_tr::split_half(&mut b, hk, k)
                    } else {
                        split_half(&mut b, hk, k)
                    };
                }
                if legacy {
                    legacy_tr::assert_canonical(&mut b, c[0]);
                    let _ = legacy_tr::candidate_to_felt(&mut b, c[1]);
                    let _ = legacy_tr::candidate_out_of_range(&mut b, c[2]);
                } else {
                    assert_canonical(&mut b, c[0]);
                    let _ = candidate_to_felt(&mut b, c[1]);
                    let _ = candidate_out_of_range(&mut b, c[2]);
                }
                census_hook::ON.with(|o| o.set(false));
                let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                format!("{:?} {:?}", b.instrs(), marks)
            };
            assert_eq!(run(true), run(false), "uniform {uniform} closed {closed}");
        }
    }
}
