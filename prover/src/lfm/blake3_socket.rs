//! The BLAKE3 arm of `LFM_HASH`. It appends BLAKE3 witnesses after the shared 28-column prefix.
//!
//! ```text
//! msg    = LE32(lane0..lane11) ‖ tag                        (52 bytes)
//! digest = BLAKE3(msg)[0..16]                               (128 bits, 1 cell)
//! ```
//!
//! | Tag | Row | Message lanes |
//! |---|---|---|
//! | `"LFMC"` | Merkle parent | Two digest cells and four zero lanes |
//! | `"LFMT"` | Fiat–Shamir step | State, operand and four zero lanes |
//! | `"LFML"` | Leaf | Accumulator and four adjacent `lo`/`hi` pairs |
//!
//! All modes use `h = IV`, a zero counter, a 52-byte block and `CHUNK_START | CHUNK_END | ROOT`.
//! The tag follows the lanes, with zero words above it. Keeping the tag in the message preserves
//! ordinary `blake3::hash` at seven rounds. Preprocessed selectors choose the tag, so a parent
//! cannot be replayed as a leaf at any depth. The 128-bit digest gives 64-bit collision resistance
//! by the birthday bound.
//!
//! A leaf absorbs four felts and chains the accumulator in one compression. Lanes 8–11 read the
//! third input cell, which `emit_unread_input_pins` zeros on digest rows. This adds no input
//! columns. Twelve lanes is the limit because lane 12 would read the capacity state.
//!
//! For halves already bounded to `u32`, Goldilocks canonicity is:
//!
//! ```text
//! v < p   <==>   NOT( hi = 2^32−1  AND  lo >= 1 )
//! ```
//!
//! The byte columns and `AreBytes` sends supply that bound. Keep the sends: with unbounded halves
//! the test stops meaning `v < p` and a felt can have multiple leaf digests.
//!
//! The lane identity binds `IN` to the byte sum the core hashes. `AreBytes` makes that sum fit a
//! `u32`. Message words only reach `add3`, so no XOR lookup bounds them. Without the sends, a
//! hinted sibling can put an arbitrary field element in the first byte and satisfy the field sum
//! for a chosen `add3` output.
//!
//! The AIR pins `MODE_P` to zero and execution rejects permute rows. Fiat–Shamir uses the compress
//! chain. The IV enters through all eight words of `h`, so [`LfmHasher::compress_out`] uses the
//! socket framing.

use stark::constraints::builder::ConstraintBuilder;
use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use crate::tables::bitwise::{BitwiseOperation, BitwiseOperationType};
use crate::tables::types::{BusId, FE, GoldilocksExtension, GoldilocksField, alu_op};

use super::blake3::{BLAKE3_IV, BLAKE3_ROUNDS, blake3_compress_rounds};
use super::blake3_chip::{
    Add2Wire, Add3Wire, Blake3Flow, ByteRef, FlowConfig, ROT_SHIFT_R, RotWire, ValueFlow, WireFlow,
    WordRef, XorWire, half_expr, run_flow, word_cols, word_expr,
};
use super::chips::hash::NUM_UNREAD_INPUT_PINS;
use super::hash::{HASH_DIGEST_FELTS, HASH_STATE_FELTS, LfmHasher};
use super::instr::HashMode;
use super::word::LfmWord;

type F = GoldilocksField;
type E = GoldilocksExtension;

// BLAKE3 framing

/// Round count shared by the socket and standalone chip through [`BLAKE3_ROUNDS`]. Both must
/// compute the same function for cost comparisons.
pub const SOCKET_ROUNDS: usize = BLAKE3_ROUNDS;

/// Guards the shared round count. Width checks can pass independently for different hashes.
const _: () = assert!(SOCKET_ROUNDS == BLAKE3_ROUNDS);

pub const NUM_G: usize = SOCKET_ROUNDS * 8;

/// Merkle parent tag. Keep the reserved `"LFMP"` value unavailable to other domains.
pub const TAG_LFMC: u32 = u32::from_le_bytes(*b"LFMC");

/// Leaf tag. Separating leaves from parents prevents replaying an internal node as a leaf at any
/// depth.
pub const TAG_LFML: u32 = u32::from_le_bytes(*b"LFML");

/// Fiat–Shamir tag. At seven rounds the message framing is standard BLAKE3.
pub const TAG_LFMT: u32 = u32::from_le_bytes(*b"LFMT");

/// Flags for a one-block root hash, matching the standard BLAKE3 hasher.
pub const FLAGS_LFMC: u32 = 0x0B;

/// Derive the byte length from the lane count to keep host and AIR framing aligned. The length
/// enters an XOR in round zero, so `WordRef::byte` requires a constant. Keeping it below 64 bytes
/// gives one compression.
pub const BLOCK_LEN_LFMC: u32 = 4 * (cols::NUM_LANES as u32 + 1);

pub const COUNTER_LFMC: u64 = 0;

/// The digest takes the low four output words.
pub const OUT_WINDOW: usize = HASH_DIGEST_FELTS;

/// Shared round count and truncation for the wire layout, reference and witness.
pub(crate) const FLOW: FlowConfig = FlowConfig {
    rounds: SOCKET_ROUNDS,
    out_window: OUT_WINDOW,
    full_output: false,
};

/// Put the tag after the little-endian lanes, then zero-pad the block.
pub fn socket_message(lanes: &[u32; cols::NUM_LANES], tag: u32) -> [u32; 16] {
    let mut m = [0u32; 16];
    m[..cols::NUM_LANES].copy_from_slice(lanes);
    m[cols::NUM_LANES] = tag;
    m
}

/// Reference with explicit domain and round count so tests can pin both round variants.
pub fn socket_digest_rounds_tagged(
    a: &[u32; 4],
    b: &[u32; 4],
    rounds: usize,
    tag: u32,
) -> [u32; 4] {
    socket_digest_lanes(&digest_row_lanes(a, b), rounds, tag)
}

/// Two digest cells and the four zeros forced by the unread-input pins.
pub fn digest_row_lanes(a: &[u32; 4], b: &[u32; 4]) -> [u32; cols::NUM_LANES] {
    let mut lanes = [0u32; cols::NUM_LANES];
    lanes[0..4].copy_from_slice(a);
    lanes[4..8].copy_from_slice(b);
    lanes
}

pub fn socket_digest_lanes(lanes: &[u32; cols::NUM_LANES], rounds: usize, tag: u32) -> [u32; 4] {
    let out = blake3_compress_rounds(
        &BLAKE3_IV,
        &socket_message(lanes, tag),
        COUNTER_LFMC,
        BLOCK_LEN_LFMC,
        FLAGS_LFMC,
        rounds,
    );
    [out[0], out[1], out[2], out[3]]
}

/// [`socket_digest_rounds_tagged`] in the MERKLE domain.
pub fn socket_digest_rounds(a: &[u32; 4], b: &[u32; 4], rounds: usize) -> [u32; 4] {
    socket_digest_rounds_tagged(a, b, rounds, TAG_LFMC)
}

/// [`socket_digest_rounds`] at the compiled-in round count — what a `Compress`
/// row proves, and what [`Blake3Permutation::compress`] computes.
pub fn socket_digest(a: &[u32; 4], b: &[u32; 4]) -> [u32; 4] {
    socket_digest_rounds(a, b, SOCKET_ROUNDS)
}

/// One transcript step at an explicit round count — the `"LFMT"` domain.
pub fn transcript_digest_rounds(state: &[u32; 4], operand: &[u32; 4], rounds: usize) -> [u32; 4] {
    socket_digest_rounds_tagged(state, operand, rounds, TAG_LFMT)
}

/// [`transcript_digest_rounds`] at the compiled-in round count — what a
/// `Transcript` row proves, and what [`Blake3Permutation::transcript`]
/// computes.
pub fn transcript_digest(state: &[u32; 4], operand: &[u32; 4]) -> [u32; 4] {
    transcript_digest_rounds(state, operand, SOCKET_ROUNDS)
}

/// Shared executor, filler and histogram tag mapping. [`TAG_SELECTOR`] expresses the same mapping
/// over preprocessed mode columns.
pub const fn tag_for_mode(mode: HashMode) -> Option<u32> {
    match mode {
        HashMode::Compress => Some(TAG_LFMC),
        HashMode::Transcript => Some(TAG_LFMT),
        HashMode::Leaf => Some(TAG_LFML),
        HashMode::Permute => None,
    }
}

// Leaf input encoding

/// Four felts fit one input cell and leave four lanes for the accumulator.
pub const FELTS_PER_LEAF: usize = 4;

/// Goldilocks `p − 1` has a maximal high half and a zero low half.
const MAX_HALF: u32 = u32::MAX;

/// Detects canonical Goldilocks encodings when both halves are already `u32`. The AIR gets that
/// bound from `AreBytes`.
pub const fn is_canonical(lo: u32, hi: u32) -> bool {
    !(hi == MAX_HALF && lo >= 1)
}

/// Splits a canonical Goldilocks value. Reject out-of-range values so the host never accepts a
/// wrapped input the AIR cannot witness.
pub fn felt_halves(v: u64) -> Option<(u32, u32)> {
    let (lo, hi) = (v as u32, (v >> 32) as u32);
    is_canonical(lo, hi).then_some((lo, hi))
}

/// A felt's halves are adjacent so the canonicity check reads one pair.
pub fn leaf_lanes(felts: &LfmWord) -> Option<[u32; 2 * FELTS_PER_LEAF]> {
    use math::field::traits::IsPrimeField;
    let mut lanes = [0u32; 2 * FELTS_PER_LEAF];
    for (i, f) in felts.iter().enumerate() {
        let (lo, hi) = felt_halves(GoldilocksField::canonical(f.value()))?;
        lanes[2 * i] = lo;
        lanes[2 * i + 1] = hi;
    }
    Some(lanes)
}

/// Encode the accumulator as digest lanes and the felt cell as checked halves. The host, filler and
/// histogram must split them identically.
pub fn leaf_row_lanes(acc: &LfmWord, felts: &LfmWord) -> Option<[u32; cols::NUM_LANES]> {
    let mut lanes = [0u32; cols::NUM_LANES];
    lanes[..cols::NUM_ACC_LANES].copy_from_slice(&lanes_of(acc)?);
    lanes[cols::NUM_ACC_LANES..].copy_from_slice(&leaf_lanes(felts)?);
    Some(lanes)
}

/// One leaf compression absorbs the felts and chains the accumulator in the message.
pub fn leaf_digest_rounds(acc: &LfmWord, felts: &LfmWord, rounds: usize) -> Option<[u32; 4]> {
    Some(socket_digest_lanes(
        &leaf_row_lanes(acc, felts)?,
        rounds,
        TAG_LFML,
    ))
}

/// [`leaf_digest_rounds`] at the compiled-in round count — what a `Leaf` row
/// proves, and what [`Blake3Permutation::leaf`] computes.
pub fn leaf_digest(acc: &LfmWord, felts: &LfmWord) -> Option<[u32; 4]> {
    leaf_digest_rounds(acc, felts, SOCKET_ROUNDS)
}

// Digest input encoding

/// Reject out-of-range lanes. Reduction would alias distinct inputs and accept lanes that cannot
/// satisfy the identity and `AreBytes`.
pub fn lanes_of(word: &LfmWord) -> Option<[u32; 4]> {
    use math::field::traits::IsPrimeField;
    let mut out = [0u32; 4];
    for (o, felt) in out.iter_mut().zip(word.iter()) {
        *o = u32::try_from(GoldilocksField::canonical(felt.value())).ok()?;
    }
    Some(out)
}

/// Inverse of [`lanes_of`]. Each felt carries four little-endian bytes.
pub fn word_of(lanes: &[u32; 4]) -> LfmWord {
    core::array::from_fn(|i| FE::from(u64::from(lanes[i])))
}

// Host-side hasher

/// BLAKE3 compression modes behind `LFM_HASH`. [`LfmHasher::admits`] rejects permutations.
pub struct Blake3Permutation;

impl LfmHasher for Blake3Permutation {
    /// [`LfmHasher::admits`] rejects permute rows and the AIR pins `MODE_P` to zero.
    fn permute(&self, _state: [FE; HASH_STATE_FELTS]) -> [FE; HASH_STATE_FELTS] {
        panic!(
            "BLAKE3 has no LFM_HASH permute socket: 12-felt permute is unspecified \
             (thoughts/blake3/socket-kats/SOCKET.md §7). Use compress, or select \
             another hasher."
        )
    }

    /// Capacity columns carry the common IV prefix. Socket compression initializes `h` from all
    /// eight IV words directly.
    fn compress_iv(&self) -> LfmWord {
        core::array::from_fn(|i| FE::from(u64::from(BLAKE3_IV[i])))
    }

    fn compress(&self, a: &LfmWord, b: &LfmWord) -> LfmWord {
        self.step(a, b, TAG_LFMC)
    }

    /// Match the AIR's single digest cell. The unused output lanes have no bus sends and are pinned
    /// to zero.
    fn compress_out(&self, a: &LfmWord, b: &LfmWord) -> [FE; HASH_STATE_FELTS] {
        Self::widen(self.compress(a, b))
    }

    /// The transcript tag prevents replaying a transcript step as a Merkle parent.
    fn transcript(&self, a: &LfmWord, b: &LfmWord) -> LfmWord {
        self.step(a, b, TAG_LFMT)
    }

    fn transcript_out(&self, a: &LfmWord, b: &LfmWord) -> [FE; HASH_STATE_FELTS] {
        Self::widen(self.transcript(a, b))
    }

    /// Split canonical Goldilocks data into halves so every message lane fits a `u32`.
    fn leaf(&self, acc: &LfmWord, felts: &LfmWord) -> LfmWord {
        word_of(&leaf_digest(acc, felts).expect(
            "leaf accumulator lane is not a u32, or a leaf felt is not canonical — admits() \
             should have rejected it (reject, never reduce)",
        ))
    }

    fn leaf_out(&self, acc: &LfmWord, felts: &LfmWord) -> [FE; HASH_STATE_FELTS] {
        Self::widen(self.leaf(acc, felts))
    }

    fn admits(&self, mode: HashMode, state: &[FE; HASH_STATE_FELTS]) -> Result<(), &'static str> {
        match mode {
            HashMode::Permute => Err(
                "BLAKE3 has no LFM_HASH permute socket (SOCKET.md §7); its AIR forces MODE_P = 0",
            ),
            // Check digest lanes in cell 0 and canonical felts in cell 1, where the AIR reads them.
            // Checking the wrong cell can pass an invalid input to the filler and panic.
            HashMode::Leaf => {
                let acc: LfmWord = core::array::from_fn(|i| state[i]);
                let felts: LfmWord = core::array::from_fn(|i| state[4 + i]);
                if lanes_of(&acc).is_none() {
                    return Err(
                        "BLAKE3 leaf accumulator lane is not a u32 (SOCKET.md obligation O1)",
                    );
                }
                if leaf_lanes(&felts).is_none() {
                    return Err(
                        "BLAKE3 leaf felt is not a canonical Goldilocks element (LEAF.md §1.1)",
                    );
                }
                Ok(())
            }
            HashMode::Compress | HashMode::Transcript => {
                let (a, b): (LfmWord, LfmWord) = (
                    core::array::from_fn(|i| state[i]),
                    core::array::from_fn(|i| state[4 + i]),
                );
                if lanes_of(&a).is_none() || lanes_of(&b).is_none() {
                    // Reject oversized digest lanes in either mode. Reduction would alias distinct
                    // inputs.
                    return Err(
                        "BLAKE3 compress input lane is not a u32 (SOCKET.md obligation O1)",
                    );
                }
                Ok(())
            }
        }
    }
}

impl Blake3Permutation {
    /// Compress and transcript share framing and supply their own tags.
    fn step(&self, a: &LfmWord, b: &LfmWord, tag: u32) -> LfmWord {
        let (a, b) = (
            lanes_of(a).expect("socket lane is not a u32 — admits() should have rejected it"),
            lanes_of(b).expect("socket lane is not a u32 — admits() should have rejected it"),
        );
        word_of(&socket_digest_rounds_tagged(&a, &b, SOCKET_ROUNDS, tag))
    }

    fn widen(digest: LfmWord) -> [FE; HASH_STATE_FELTS] {
        let mut out = [FE::zero(); HASH_STATE_FELTS];
        out[0..HASH_DIGEST_FELTS].clone_from_slice(&digest);
        out
    }
}

// Column layout

/// Preserve the shared `IN`, `S` and `OUT` offsets for the `LFM_HASH` tuple. BLAKE3 witnesses start
/// at [`LANES`].
pub mod cols {
    pub use crate::lfm::chips::hash::cols::{
        IN_ADDR0, IN_ADDR1, IN_ADDR2, IN0, MODE_C, MODE_L, MODE_P, MODE_T, MULT0, MULT1, MULT2,
        OUT_ADDR0, OUT_ADDR1, OUT_ADDR2, OUT0, PREP_WIDTH, S8, SHARED_VALUE_COLUMNS,
    };

    use super::{FELTS_PER_LEAF, HASH_DIGEST_FELTS, NUM_G, OUT_WINDOW};

    /// Constraint gate and bus multiplicity. The registrar fixes the selectors in preprocessing,
    /// binding the gate and tag.
    pub const MU_COLUMNS: [usize; 3] = [MODE_C, MODE_T, MODE_L];

    /// On leaf rows, lanes above [`NUM_ACC_LANES`] are felt halves. Use the digest-only gate for
    /// direct input identities there.
    pub const DIGEST_MODE_COLUMNS: [usize; 2] = [MODE_C, MODE_T];

    /// First appended witness column: the byte decomposition of the input lanes,
    /// 4 bytes each, little-endian (`lane_byte`).
    pub const LANES: usize = PREP_WIDTH + SHARED_VALUE_COLUMNS;

    /// Lanes shared by the first digest and leaf accumulator take the same identity.
    pub const NUM_ACC_LANES: usize = HASH_DIGEST_FELTS;

    /// The leaf rate fixes the lane count. Digest modes rely on the unread-input pins for the last
    /// four lanes.
    pub const NUM_LANES: usize = NUM_ACC_LANES + 2 * FELTS_PER_LEAF;

    /// The mixing core: one 60-cell block per G-instance, laid out exactly as
    /// `blake3_chip::cols` lays one out (56 byte cells + 4 carry bits).
    pub const G: usize = LANES + 4 * NUM_LANES;
    pub const G_SIZE: usize = 60;

    /// Feed-forward output bytes — only the truncation window's four words.
    pub const OUTW: usize = G + NUM_G * G_SIZE;

    /// The leaf uses the `LFM_BITDEC` flag-and-inverse pattern on halves. The shared row width
    /// includes these columns in every mode.
    pub const CANON: usize = OUTW + 4 * OUT_WINDOW;

    pub const NUM_COLUMNS: usize = CANON + 2 * FELTS_PER_LEAF;

    // Share G-block offsets with `blake3_chip::cols` so both chips use the same wiring.
    pub use crate::lfm::blake3_chip::cols::{
        G_A1, G_A1_C, G_A2, G_A2_C, G_C1, G_C2, G_R1, G_R2, G_X1, G_X2, G_X3, G_X4,
    };

    /// Byte `b` of input lane `lane` (0..[`NUM_LANES`]).
    #[inline]
    pub const fn lane_byte(lane: usize, b: usize) -> usize {
        LANES + 4 * lane + b
    }

    /// Base column of G-block `g`.
    #[inline]
    pub const fn g_base(g: usize) -> usize {
        G + g * G_SIZE
    }

    /// Byte `b` of digest word `i` (0..4).
    #[inline]
    pub const fn out_byte(i: usize, b: usize) -> usize {
        OUTW + 4 * i + b
    }

    /// Felt `i`'s canonicity flag: 1 exactly when its high half is maximal.
    #[inline]
    pub const fn canon_z(i: usize) -> usize {
        CANON + 2 * i
    }

    /// Felt `i`'s inverse witness for `(2^32 − 1) − hi`, zero when that is zero.
    #[inline]
    pub const fn canon_ginv(i: usize) -> usize {
        CANON + 2 * i + 1
    }

    /// Leaf felts come from the second input cell, above the accumulator, as in
    /// [`super::lanes_from_cells`].
    #[inline]
    pub const fn leaf_felt(i: usize) -> usize {
        IN0 + NUM_ACC_LANES + i
    }

    /// Low half of felt `i`, adjacent to its high half for the canonicity check.
    #[inline]
    pub const fn leaf_lo_lane(i: usize) -> usize {
        NUM_ACC_LANES + 2 * i
    }

    /// Message lane carrying felt `i`'s HIGH half.
    #[inline]
    pub const fn leaf_hi_lane(i: usize) -> usize {
        NUM_ACC_LANES + 2 * i + 1
    }
}

/// Value columns the census counts: everything past the preprocessed prefix.
pub const MAIN_COLUMNS: usize = cols::NUM_COLUMNS - cols::PREP_WIDTH;

// Wire layout

/// The tag word is a linear form of the mode columns. The preprocessed commitment is bound into
/// `lfm_program_id`. The mode-sum check rejects two active bits, and the registrar's one-hot check
/// excludes fractional splits that would blend tags.
const TAG_SELECTOR: &[(usize, u32)] = &[
    (cols::MODE_C, TAG_LFMC),
    (cols::MODE_T, TAG_LFMT),
    (cols::MODE_L, TAG_LFML),
    // `MODE_P` is pinned to zero because this arm has no permute domain.
];

/// Put the tag immediately after the lanes to match `LE32(lanes) ‖ tag` as the lane count changes.
/// It needs no witness or range lookup because it comes from preprocessed modes and message words
/// reach only `add3`.
fn message_word_ref(i: usize) -> WordRef {
    match i {
        i if i < cols::NUM_LANES => WordRef::Cols(word_cols(cols::lane_byte(i, 0))),
        i if i == cols::NUM_LANES => WordRef::ModeSelected(TAG_SELECTOR),
        _ => WordRef::Const(0),
    }
}

/// Instantiate [`run_flow`] with the socket's framing and column bases.
struct SocketWire(WireFlow);

impl Blake3Flow for SocketWire {
    type Word = WordRef;

    /// All eight IV words are constants, so the input state needs no witness columns.
    fn input_h(&mut self, i: usize) -> WordRef {
        WordRef::Const(BLAKE3_IV[i])
    }

    /// `v[12..16] = t_lo, t_hi, block_len, flags` — all constants here.
    fn input_v12(&mut self, j: usize) -> WordRef {
        WordRef::Const(
            [
                COUNTER_LFMC as u32,
                (COUNTER_LFMC >> 32) as u32,
                BLOCK_LEN_LFMC,
                FLAGS_LFMC,
            ][j],
        )
    }

    fn iv_const(&mut self, i: usize) -> WordRef {
        WordRef::Const(BLAKE3_IV[i])
    }

    fn add3(&mut self, g: usize, half: usize, a: WordRef, b: WordRef, m_idx: usize) -> WordRef {
        let base = cols::g_base(g);
        let s = word_cols(base + if half == 0 { cols::G_A1 } else { cols::G_A2 });
        let cbase = base
            + if half == 0 {
                cols::G_A1_C
            } else {
                cols::G_A2_C
            };
        self.0.add3s.push(Add3Wire {
            a,
            b,
            m: message_word_ref(m_idx),
            s,
            c1: cbase,
            c2: cbase + 1,
        });
        WordRef::Cols(s)
    }

    fn add2(&mut self, g: usize, half: usize, a: WordRef, b: WordRef) -> WordRef {
        let s = word_cols(cols::g_base(g) + if half == 0 { cols::G_C1 } else { cols::G_C2 });
        self.0.add2s.push(Add2Wire { a, b, s });
        WordRef::Cols(s)
    }

    fn xor(&mut self, g: usize, slot: usize, a: WordRef, b: WordRef) -> WordRef {
        let off = match slot {
            0 => cols::G_X1,
            1 => cols::G_X2,
            2 => cols::G_X3,
            _ => cols::G_X4,
        };
        let out = word_cols(cols::g_base(g) + off);
        self.0.xors.push(XorWire { a, b, out });
        WordRef::Cols(out)
    }

    fn rotr16(&mut self, w: WordRef) -> WordRef {
        w.rotr_bytes(2)
    }

    fn rotr8(&mut self, w: WordRef) -> WordRef {
        w.rotr_bytes(1)
    }

    fn rot_shift(&mut self, g: usize, half: usize, w: WordRef) -> WordRef {
        let base = cols::g_base(g) + if half == 0 { cols::G_R1 } else { cols::G_R2 };
        let y = word_cols(base + 8);
        self.0.rots.push(RotWire {
            input: w,
            sll_lo: [base, base + 1],
            sllc_lo: [base + 2, base + 3],
            sll_hi: [base + 4, base + 5],
            sllc_hi: [base + 6, base + 7],
            y,
            r: ROT_SHIFT_R[half],
        });
        WordRef::Cols(y)
    }

    fn feed_forward_low(&mut self, i: usize, vi: WordRef, vi8: WordRef) {
        self.0.xors.push(XorWire {
            a: vi,
            b: vi8,
            out: word_cols(cols::out_byte(i, 0)),
        });
    }

    /// [`FLOW`] emits only the four digest words.
    fn feed_forward_high(&mut self, _i: usize, _vi8: WordRef, _hi: WordRef) {
        unreachable!("the socket's truncation window produces no high output words")
    }
}

/// Canonical wiring order, shared by bus senders and [`fill_socket_witness`].
fn socket_wires() -> WireFlow {
    let mut w = SocketWire(WireFlow {
        add3s: Vec::with_capacity(NUM_G * 2),
        add2s: Vec::with_capacity(NUM_G * 2),
        xors: Vec::with_capacity(NUM_G * 4 + OUT_WINDOW),
        rots: Vec::with_capacity(NUM_G * 2),
    });
    run_flow(&mut w, FLOW);
    w.0
}

/// Interpret the same dataflow on twelve `u32` lanes. Leaf halves share the digest layout. The tag
/// enters the first round and affects the lookup tuples downstream.
fn socket_values(lanes: &[u32; cols::NUM_LANES], tag: u32) -> ValueFlow {
    ValueFlow::compute_with(
        &BLAKE3_IV,
        &socket_message(lanes, tag),
        COUNTER_LFMC,
        BLOCK_LEN_LFMC,
        FLAGS_LFMC,
        FLOW,
    )
}

// BITWISE bus

fn direct(col: usize) -> BusValue {
    BusValue::Packed {
        start_column: col,
        packing: stark::lookup::Packing::Direct,
    }
}

fn byte_bus_value(b: ByteRef) -> BusValue {
    match b {
        ByteRef::Col(c) => direct(c),
        ByteRef::Const(v) => BusValue::constant(u64::from(v)),
    }
}

/// BITWISE sends follow [`socket_wires`] order. `ByteAlu[XOR]` pins the output and bounds both
/// input bytes. `AreBytes` bounds the rotation fragments. With `2^16` invertible, the tight
/// `SLL` bound fixes the shifted remainder uniquely. `AreBytes` also bounds message bytes,
/// which never reach XOR.
pub fn bitwise_interactions() -> Vec<BusInteraction> {
    let wires = socket_wires();
    let mut interactions =
        Vec::with_capacity(4 * wires.xors.len() + 4 * wires.rots.len() + 2 * cols::NUM_LANES);
    let mu = || {
        Multiplicity::Sum3(
            cols::MU_COLUMNS[0],
            cols::MU_COLUMNS[1],
            cols::MU_COLUMNS[2],
        )
    };

    for xw in &wires.xors {
        for b in 0..4 {
            interactions.push(BusInteraction::sender(
                BusId::ByteAlu,
                mu(),
                vec![
                    BusValue::constant(alu_op::XOR as u64),
                    byte_bus_value(xw.a.byte(b)),
                    byte_bus_value(xw.b.byte(b)),
                    direct(xw.out[b]),
                ],
            ));
        }
    }

    for rw in &wires.rots {
        for pair in [rw.sll_lo, rw.sllc_lo, rw.sll_hi, rw.sllc_hi] {
            interactions.push(BusInteraction::sender(
                BusId::AreBytes,
                mu(),
                vec![direct(pair[0]), direct(pair[1])],
            ));
        }
    }

    for lane in 0..cols::NUM_LANES {
        for p in 0..2 {
            interactions.push(BusInteraction::sender(
                BusId::AreBytes,
                mu(),
                vec![
                    direct(cols::lane_byte(lane, 2 * p)),
                    direct(cols::lane_byte(lane, 2 * p + 1)),
                ],
            ));
        }
    }

    interactions
}

/// Mirror [`bitwise_interactions`] in send order using [`ValueFlow`]. The tag affects round-zero
/// mixing, so a different tag gives the wrong lookup multiplicities.
pub fn bitwise_ops_for(rows: &[([u32; cols::NUM_LANES], u32)]) -> Vec<BitwiseOperation> {
    let mut out = Vec::with_capacity(
        rows.len() * (4 * (NUM_G * 4 + OUT_WINDOW) + 4 * NUM_G * 2 + 2 * cols::NUM_LANES),
    );

    for (lanes, tag) in rows {
        let flow = socket_values(lanes, *tag);
        for &(x, y, _out) in &flow.xors {
            for byte in 0..4 {
                out.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::ByteAluXor,
                    ((x >> (8 * byte)) & 0xFF) as u8,
                    ((y >> (8 * byte)) & 0xFF) as u8,
                ));
            }
        }
        for &(sll_lo, sllc_lo, sll_hi, sllc_hi, _y) in &flow.rots {
            for hw in [sll_lo, sllc_lo, sll_hi, sllc_hi] {
                out.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::AreBytes,
                    (hw & 0xFF) as u8,
                    (hw >> 8) as u8,
                ));
            }
        }
        for &lane in lanes.iter() {
            for p in 0..2 {
                out.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::AreBytes,
                    ((lane >> (16 * p)) & 0xFF) as u8,
                    ((lane >> (16 * p + 8)) & 0xFF) as u8,
                ));
            }
        }
    }

    out
}

// Trace witness

#[inline]
fn set_word_bytes(row: &mut [FE], col: usize, w: u32) {
    for b in 0..4 {
        row[col + b] = FE::from(u64::from((w >> (8 * b)) as u8));
    }
}

/// Read inputs and mode from the row so the witness uses the same lanes and tag as the AIR.
///
/// # Panics
///
/// If the row has an out-of-range input or selects an unsupported mode. Execution checks admission
/// before filling the trace.
pub fn fill_socket_witness(row: &mut [FE]) {
    let tag = tag_from_row(row);
    fill_socket_witness_tagged(row, tag);
}

/// Evaluate the host counterpart of [`TAG_SELECTOR`] from the preprocessed modes.
///
/// # Panics
///
/// If the row selects no supported domain. The filler receives real rows only.
fn tag_from_row(row: &[FE]) -> u32 {
    let one = FE::one();
    let set: Vec<u32> = TAG_SELECTOR
        .iter()
        .filter(|(col, _)| row[*col] == one)
        .map(|(_, tag)| *tag)
        .collect();
    match set[..] {
        [tag] => tag,
        _ => panic!(
            "a BLAKE3 hash row must select EXACTLY ONE of the domains this arm \
             has a socket for (MODE_C, MODE_T, MODE_L). None set means a permute \
             or padding row reached the socket witness filler; more than one is a \
             row the registrar's one-hot check should already have refused. \
             Either way its AIR cannot prove the row."
        ),
    }
}

/// Cell 0 supplies digest lanes in every mode. Digest rows read the next eight lanes directly, with
/// the last four zeroed by the AIR. Leaf rows split the second cell's four felts. Share this split
/// between the trace and histogram so their tuples balance.
pub fn lanes_from_cells(is_leaf: bool, cells: &[LfmWord; 3]) -> [u32; cols::NUM_LANES] {
    let mut lanes = [0u32; cols::NUM_LANES];
    lanes[..cols::NUM_ACC_LANES]
        .copy_from_slice(&lanes_of(&cells[0]).expect("socket lane is not a u32 (O1)"));
    if is_leaf {
        lanes[cols::NUM_ACC_LANES..].copy_from_slice(
            &leaf_lanes(&cells[1]).expect("leaf felt is not canonical (LEAF.md §1.1)"),
        );
    } else {
        for (k, cell) in cells[1..].iter().enumerate() {
            let base = cols::NUM_ACC_LANES + 4 * k;
            lanes[base..base + 4]
                .copy_from_slice(&lanes_of(cell).expect("compress lane is not a u32 (O1)"));
        }
    }
    lanes
}

/// [`lanes_from_cells`] using row selectors. Dispatch on `MODE_L` so rejection tests can fill rows
/// with fractional selectors.
fn lanes_from_row(row: &[FE]) -> [u32; cols::NUM_LANES] {
    let cell = |base: usize| -> LfmWord { core::array::from_fn(|i| row[base + i]) };
    lanes_from_cells(
        row[cols::MODE_L] == FE::one(),
        &[cell(cols::IN0), cell(cols::IN0 + 4), cell(cols::IN0 + 8)],
    )
}

/// The `LFM_BITDEC` flag-and-inverse pattern. `Z_i` marks a maximal high half and `GINV_i` inverts
/// its gap from the maximum when the gap is nonzero.
fn fill_canonicity_witness(row: &mut [FE], lanes: &[u32; cols::NUM_LANES]) {
    for i in 0..FELTS_PER_LEAF {
        let hi = lanes[cols::leaf_hi_lane(i)];
        let g = u64::from(MAX_HALF - hi);
        let (z, ginv) = if g == 0 {
            (FE::one(), FE::zero())
        } else {
            (
                FE::zero(),
                FE::from(g).inv().expect("a nonzero field element inverts"),
            )
        };
        row[cols::canon_z(i)] = z;
        row[cols::canon_ginv(i)] = ginv;
    }
}

/// Lets rejection tests fill a witness for a tag that disagrees with the row's selectors.
/// Production derives the tag in [`fill_socket_witness`].
pub(crate) fn fill_socket_witness_tagged(row: &mut [FE], tag: u32) {
    // Read lanes by mode so tests can change the hash tag independently and exercise domain
    // confusion.
    let lanes = lanes_from_row(row);

    for (lane, &v) in lanes.iter().enumerate() {
        set_word_bytes(row, cols::lane_byte(lane, 0), v);
    }
    // Initialize every row's canonicity witnesses. Only `MODE_L` enables the constraints.
    fill_canonicity_witness(row, &lanes);

    let flow = socket_values(&lanes, tag);
    let mut a3 = flow.add3s.iter();
    let mut a2 = flow.add2s.iter();
    let mut xo = flow.xors.iter();
    let mut ro = flow.rots.iter();
    for g in 0..NUM_G {
        let base = cols::g_base(g);
        for half in 0..2 {
            let (s_off, c_off, x_off, c2_off, x2_off, r_off) = if half == 0 {
                (
                    cols::G_A1,
                    cols::G_A1_C,
                    cols::G_X1,
                    cols::G_C1,
                    cols::G_X2,
                    cols::G_R1,
                )
            } else {
                (
                    cols::G_A2,
                    cols::G_A2_C,
                    cols::G_X3,
                    cols::G_C2,
                    cols::G_X4,
                    cols::G_R2,
                )
            };
            let &(s, c1, c2) = a3.next().expect("add3 count");
            set_word_bytes(row, base + s_off, s);
            row[base + c_off] = FE::from(u64::from(c1));
            row[base + c_off + 1] = FE::from(u64::from(c2));

            let &(_, _, x) = xo.next().expect("xor count");
            set_word_bytes(row, base + x_off, x);

            let &c = a2.next().expect("add2 count");
            set_word_bytes(row, base + c2_off, c);

            let &(_, _, x2) = xo.next().expect("xor count");
            set_word_bytes(row, base + x2_off, x2);

            let &(sll_lo, sllc_lo, sll_hi, sllc_hi, y) = ro.next().expect("rot count");
            let hw = |v: u16, k: usize| FE::from(u64::from((v >> (8 * k)) as u8));
            for (k, v) in [sll_lo, sllc_lo, sll_hi, sllc_hi].into_iter().enumerate() {
                row[base + r_off + 2 * k] = hw(v, 0);
                row[base + r_off + 2 * k + 1] = hw(v, 1);
            }
            set_word_bytes(row, base + r_off + 8, y);
        }
    }

    for i in 0..OUT_WINDOW {
        set_word_bytes(row, cols::out_byte(i, 0), flow.out[i]);
        debug_assert_eq!(
            row[cols::OUT0 + i],
            FE::from(u64::from(flow.out[i])),
            "the digest lane the executor wrote is the one the mixing core produced"
        );
    }
}

// Constraints

/// Framing constraints precede 16 constraints per G: two add3 blocks, two add2 carry checks and two
/// rotation blocks.
pub const NUM_CONSTRAINTS: usize = CORE_IDX + 16 * NUM_G;

/// First mixing-core constraint index — everything below it is framing.
const CORE_IDX: usize = LEAF_IDX + LEAF_CONSTRAINTS_PER_FELT * FELTS_PER_LEAF;

/// First lane identity, after the capacity, mode and permute checks.
pub const LANE_IDX: usize = 6;

/// Derive this index from [`cols::NUM_LANES`]. A stale literal can overlap the lane block and leave
/// message lanes unbound. The release test checks that each index is emitted once.
const OUT_PIN_IDX: usize = LANE_IDX + cols::NUM_LANES;

/// First digest-recomposition index.
const DIGEST_IDX: usize = OUT_PIN_IDX + 8;

/// First unread-input pin, exposed so tests can check the exact failed constraints.
pub const UNREAD_IDX: usize = DIGEST_IDX + OUT_WINDOW;

/// First leaf constraint, exposed so tests can address each halves or canonicity check.
pub const LEAF_IDX: usize = UNREAD_IDX + NUM_UNREAD_INPUT_PINS;

/// Constraints per leaf felt: the halves binding, then `canon-a/b/c`.
pub const LEAF_CONSTRAINTS_PER_FELT: usize = 4;

/// Constraints and sends use the real-mode sum, making zero padding inert. Blowup 2 relies on
/// degree at most three. Keep two carry bits for add3 since gating a ternary carry polynomial would
/// raise the degree to four.
pub fn eval<B: ConstraintBuilder<F, E>>(b: &mut B) {
    let mu = |b: &B| {
        let [c, t, l] = cols::MU_COLUMNS;
        b.main(0, c) + b.main(0, t) + b.main(0, l)
    };
    let digest_mu = |b: &B| {
        let [c, t] = cols::DIGEST_MODE_COLUMNS;
        b.main(0, c) + b.main(0, t)
    };
    let mode_c = b.main(0, cols::MODE_C);
    let mode_t = b.main(0, cols::MODE_T);
    let mode_l = b.main(0, cols::MODE_L);
    let mode_p = b.main(0, cols::MODE_P);

    // Match the shared hash prefix's capacity copy. With `MODE_P` pinned to zero, every real row
    // carries the IV here.
    for (k, iv) in BLAKE3_IV.iter().take(4).enumerate() {
        let s = b.main(0, cols::S8 + k);
        let in_i = b.main(0, cols::IN0 + 8 + k);
        let iv_i = b.const_base(u64::from(*iv));
        let m = mu(b);
        b.emit_base(k, s - (mode_p.clone() * in_i + m * iv_i));
    }

    // The mode sum is a bit, ruling out two active bit selectors. Fractional splits could still
    // blend tags, so the registrar must enforce one-hot preprocessed modes.
    let mode_sum = mode_c + mode_t + mode_l.clone() + mode_p.clone();
    let one = b.one();
    b.emit_base(4, mode_sum.clone() * (one - mode_sum));

    // Pin the permute selector so a program cannot prove an unsupported permutation.
    b.emit_base(5, mode_p);

    // Bind each input to the exact byte sum the core hashes. The matching `AreBytes` sends are the
    // only message bound and keep the sum below `2^32`, so `add3` cannot pick outputs via field
    // wraparound.
    //
    // Lanes 0–3 use the full gate to bind the leaf accumulator. Above lane 3 the direct identities
    // apply to digest rows. Leaf rows use the halves block below.
    //
    // On digest rows the unread-input pins zero the third cell. With `AreBytes`, the last four
    // identities force all sixteen message bytes to zero. Dropping them would free four words in
    // the parent message.
    for lane in 0..cols::NUM_LANES {
        let felt = b.main(0, cols::IN0 + lane);
        let bytes = word_expr(b, &WordRef::Cols(word_cols(cols::lane_byte(lane, 0))));
        let m = if lane < cols::NUM_ACC_LANES {
            mu(b)
        } else {
            digest_mu(b)
        };
        b.emit_base(LANE_IDX + lane, m * (felt - bytes));
    }

    // Pin the two unused cells, including on padding. Their multiplicities are zero.
    for j in 0..8 {
        let out = b.main(0, cols::OUT0 + HASH_DIGEST_FELTS + j);
        b.emit_base(OUT_PIN_IDX + j, out);
    }

    // `ByteAlu[XOR]` bounds the output bytes, so recomposition forces each digest lane into `u32`
    // without a second range check.
    for i in 0..OUT_WINDOW {
        let felt = b.main(0, cols::OUT0 + i);
        let bytes = word_expr(b, &WordRef::Cols(word_cols(cols::out_byte(i, 0))));
        let m = mu(b);
        b.emit_base(DIGEST_IDX + i, m * (felt - bytes));
    }

    // Use the shared pins derived from `HashMode::num_input_cells`. They also protect arms that
    // read the unread lanes in their equations, where dropping a pin can give a leaf free message
    // data.
    let next = crate::lfm::chips::hash::emit_unread_input_pins(b, UNREAD_IDX);
    debug_assert_eq!(next, LEAF_IDX);

    // Bind each felt in the second cell to its two halves. `AreBytes` bounds both halves, so
    // excluding maximal `hi` with nonzero `lo` enforces the Goldilocks modulus. Without that
    // exclusion one felt can hash under two encodings.
    //
    // The first two checks pin the `LFM_BITDEC`-style flag `Z` to indicate zero gap. The third
    // forces a zero low half when that flag is set.
    let two_32_leaf = b.const_base(1u64 << 32);
    let max_half = b.const_base(u64::from(MAX_HALF));
    for i in 0..FELTS_PER_LEAF {
        let lo = word_expr(
            b,
            &WordRef::Cols(word_cols(cols::lane_byte(cols::leaf_lo_lane(i), 0))),
        );
        let hi = word_expr(
            b,
            &WordRef::Cols(word_cols(cols::lane_byte(cols::leaf_hi_lane(i), 0))),
        );
        let v = b.main(0, cols::leaf_felt(i));
        let z = b.main(0, cols::canon_z(i));
        let ginv = b.main(0, cols::canon_ginv(i));
        let g = max_half.clone() - hi.clone();
        let base = LEAF_IDX + LEAF_CONSTRAINTS_PER_FELT * i;

        // binding: the felt IS its two halves.
        b.emit_base(
            base,
            mode_l.clone() * (v - lo.clone() - hi * two_32_leaf.clone()),
        );
        // canon-a: G ≠ 0 ⇒ Z = 0.
        b.emit_base(base + 1, mode_l.clone() * z.clone() * g.clone());
        // canon-b: G = 0 ⇒ Z = 1.
        let one = b.one();
        b.emit_base(base + 2, mode_l.clone() * (one - z.clone() - g * ginv));
        // The preceding checks make `Z` detect maximal `hi`. Use it to force `lo` to zero.
        b.emit_base(base + 3, mode_l.clone() * z * lo);
    }

    let wires = socket_wires();
    let mut idx = CORE_IDX;

    let two_32 = b.const_base(1u64 << 32);
    let inv_2_32 = b.const_base(crate::constraints::templates::INV_SHIFT_32);

    // add3: μ·(a + b + m − s − 2^32·(c1+c2)) = 0; μ·ci·(1−ci) = 0.
    for aw in &wires.add3s {
        let a = word_expr(b, &aw.a);
        let bb = word_expr(b, &aw.b);
        let m_w = word_expr(b, &aw.m);
        let s = word_expr(b, &WordRef::Cols(aw.s));
        let c1 = b.main(0, aw.c1);
        let c2 = b.main(0, aw.c2);
        let sum_id = a + bb + m_w - s - (c1.clone() + c2.clone()) * two_32.clone();
        let m = mu(b);
        b.emit_base(idx, m * sum_id);
        idx += 1;
        for c in [c1, c2] {
            let one = b.one();
            let m = mu(b);
            b.emit_base(idx, m * c.clone() * (one - c));
            idx += 1;
        }
    }

    // Booleanity of `(a + b − s)·2^−32` forces a difference of zero or one carry. The byte bounds
    // make this the integer add2 relation without a carry column.
    for aw in &wires.add2s {
        let a = word_expr(b, &aw.a);
        let bb = word_expr(b, &aw.b);
        let s = word_expr(b, &WordRef::Cols(aw.s));
        let carry = (a + bb - s) * inv_2_32.clone();
        let one = b.one();
        let m = mu(b);
        b.emit_base(idx, m * carry.clone() * (one - carry));
        idx += 1;
    }

    // Rotation needs invertible `2^16` and the tight `AreBytes` bound on `SLL` to fix the low
    // remainder.
    for rw in &wires.rots {
        let (xlo, xhi) = match &rw.input {
            WordRef::Cols(c) => (half_expr(b, &[c[0], c[1]]), half_expr(b, &[c[2], c[3]])),
            WordRef::Const(_) | WordRef::ModeSelected(_) => {
                unreachable!("shift inputs are always committed XOR outputs")
            }
        };
        let sll_lo = half_expr(b, &rw.sll_lo);
        let sllc_lo = half_expr(b, &rw.sllc_lo);
        let sll_hi = half_expr(b, &rw.sll_hi);
        let sllc_hi = half_expr(b, &rw.sllc_hi);
        let ylo = half_expr(b, &[rw.y[0], rw.y[1]]);
        let yhi = half_expr(b, &[rw.y[2], rw.y[3]]);
        let two_r = b.const_base(1u64 << rw.r);
        let two_16 = b.const_base(65536);

        let m = mu(b);
        b.emit_base(
            idx,
            m * (xlo * two_r.clone() - sllc_lo.clone() * two_16.clone() - sll_lo.clone()),
        );
        idx += 1;
        let m = mu(b);
        b.emit_base(
            idx,
            m * (xhi * two_r - sllc_hi.clone() * two_16 - sll_hi.clone()),
        );
        idx += 1;
        let m = mu(b);
        b.emit_base(idx, m * (ylo - sll_hi - sllc_lo));
        idx += 1;
        let m = mu(b);
        b.emit_base(idx, m * (yhi - sll_lo - sllc_hi));
        idx += 1;
    }

    debug_assert_eq!(
        idx, NUM_CONSTRAINTS,
        "every declared constraint index must be emitted exactly once"
    );
}
