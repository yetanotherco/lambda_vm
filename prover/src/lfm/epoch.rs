//! The transcript pieces the W-LFM emitters share with the retired epoch replay: a
//! commitment root's cells ([`RootCells`]) and the grinding-nonce check
//! ([`emit_grinding_check`]).

use crate::tables::types::FE;

use super::builder::{Bit, Felt, LfmBuilder};
use super::layout::keccak::DIGEST_WORDS;
use super::transcript_replay::{ByteString, TranscriptReplay};

/// The grinding prefix, `crypto/stark/src/grinding.rs`'s `PREFIX`.
const GRINDING_PREFIX: [u8; 8] = 0x0123_4567_89ab_cded_u64.to_be_bytes();

/// Share one commitment root and unpacking between transcript absorption and Merkle comparison. Its
/// provenance determines whether to use [`Self::constant`], [`Self::from_digest`] or
/// [`Self::hint`].
#[derive(Clone)]
pub struct RootCells {
    /// The root as the configuration's digest cells — TWO on a byte hash, ONE on
    /// an algebraic one.
    digest: super::edsl::WrapDigest,
    /// Cache the unpacked lanes with one entry per digest cell. The configured hash determines the
    /// width.
    pub lanes: Vec<[Felt; 4]>,
}

impl RootCells {
    /// Arena words one root occupies — the configuration's digest cell count.
    ///
    /// Read from the emitter's own `WrapDigest` shape rather than restated, so
    /// the machine side and `proof_arena`'s writer cannot disagree about it.
    pub fn words_per_root(b: &LfmBuilder) -> u32 {
        if b.wrap_hash().one_cell_digest() {
            1
        } else {
            DIGEST_WORDS as u32
        }
    }

    /// Read and unpack a root at `base`. Advance arena cursors by [`RootCells::words_per_root`] to
    /// match the configured width.
    pub fn hint(b: &mut LfmBuilder, arena: super::instr::ArenaId, base: u32) -> Self {
        let n = Self::words_per_root(b);
        let words: Vec<_> = (0..n).map(|i| b.hint_word(arena, base + i)).collect();
        Self::from_cells(b, &words)
    }

    /// A root already in hand as the configuration's digest cells.
    fn from_cells(b: &mut LfmBuilder, cells: &[super::builder::Cell]) -> Self {
        RootCells {
            digest: super::edsl::WrapDigest::from_cells(cells),
            lanes: cells.iter().map(|c| b.unpack(*c)).collect(),
        }
    }

    /// The root as the configuration's digest cells — what a comparison against
    /// a computed digest takes.
    pub fn digest(&self) -> super::edsl::WrapDigest {
        self.digest
    }

    /// Absorb a root using the transcript's configured digest layout.
    pub fn absorb(&self, b: &mut LfmBuilder, t: &mut TranscriptReplay) {
        t.append_root_cells(b, self.digest.cells());
    }

    /// Construct a byte-hash root for callers that already hold its eight halves.
    pub fn from_halves(b: &mut LfmBuilder, halves: &[Felt]) -> Self {
        assert_eq!(
            halves.len(),
            4 * DIGEST_WORDS,
            "a byte root is eight halves"
        );
        let cells: Vec<_> = halves
            .chunks(4)
            .map(|c| b.pack_word([c[0], c[1], c[2], c[3]]))
            .collect();
        Self::from_cells(b, &cells)
    }

    /// Serialize a root for the byte-stream `program_id` fold. `recursion::program_id_from_digest`
    /// uses Keccak regardless of the proof hash, so keep the canonical byte encoding on both arms.
    pub fn byte_halves(&self, b: &mut LfmBuilder) -> Vec<Felt> {
        if b.wrap_hash().one_cell_digest() {
            let mut out = Vec::with_capacity(4 * DIGEST_WORDS);
            for lanes in &self.lanes {
                for lane in lanes {
                    out.extend_from_slice(&super::transcript_replay::felt_be_halves(b, *lane));
                }
            }
            return out;
        }
        self.lanes_flat()
    }

    /// Flatten lanes in the configured order. A byte hash yields `u32` halves and an algebraic hash
    /// yields whole felts. For absorption use [`RootCells::absorb`].
    pub fn lanes_flat(&self) -> Vec<Felt> {
        self.lanes.iter().flatten().copied().collect()
    }

    /// [`RootCells::absorb`] where the segment cursor is not 4-byte aligned.
    pub fn absorb_misaligned(&self, b: &mut LfmBuilder, t: &mut TranscriptReplay) {
        t.append_root_cells_misaligned(b, self.digest.cells());
    }

    /// Intern roots that depend only on proof options, such as BITWISE and KECCAK_RC. A per-proof
    /// root in program text would change program identity with each proof.
    pub fn constant(b: &mut LfmBuilder, root: &[u8; 4 * 4 * DIGEST_WORDS]) -> Self {
        // A Poseidon1 digest serialises the same way (`p1_commit`'s node
        // encoding is `digest_to_commitment`), so one conversion serves both.
        if b.wrap_hash().one_cell_digest() {
            // ★ The same 32 bytes read as the FOUR CANONICAL FELTS an algebraic
            // backend serialised them from — one interned cell, not eight
            // interned halves. The conversion is the backend's own, not a
            // second spelling of it.
            let cell = super::algebraic_commit::commitment_to_digest(root);
            let d = b.digest_const(cell);
            return Self::from_cells(b, &[d.as_cell()]);
        }
        let halves: Vec<Felt> = root
            .chunks(4)
            .map(|c| {
                let mut bytes = [0u8; 4];
                bytes.copy_from_slice(c);
                b.felt_const(FE::from(u64::from(u32::from_le_bytes(bytes))))
            })
            .collect();
        let cells: Vec<_> = (0..DIGEST_WORDS)
            .map(|w| {
                let lane = |j: usize| halves[4 * w + j];
                b.pack_word([lane(0), lane(1), lane(2), lane(3)])
            })
            .collect();
        Self::from_cells(b, &cells)
    }

    /// Unpack the machine's computed root once. The REGISTER commitment must derive from the
    /// carried `reg_fini` cells. A hinted root would leave the register boundary unbound.
    pub fn from_digest(b: &mut LfmBuilder, digest: super::edsl::WrapDigest) -> Self {
        Self::from_cells(b, digest.cells())
    }
}

/// Verify the grinding nonce — `grinding::is_valid_nonce`.
///
/// Two keccaks: the inner hash over `PREFIX ‖ state ‖ factor` (41 bytes) and
/// the outer over `inner ‖ nonce_be` (40 bytes).
///
/// The predicate is `u64::from_be_bytes(digest[..8]) < 2^(64 − g)` — "the top
/// `g` bits of the digest's first eight bytes, read big-endian, are zero". Those
/// eight bytes are lanes 0 and 1 of the digest's first WORD, and a lane is four
/// bytes LITTLE-endian, so byte `i` of the big-endian run is bit-range
/// `[8·(i mod 4), 8·(i mod 4) + 8)` of lane `i / 4`. The check is therefore a
/// bit decomposition of at most two lanes plus a run of zero assertions — no
/// comparison and no 64-bit arithmetic, because the bound is a power of two.
///
/// Skipping the check would not merely be untidy: the nonce is absorbed, so
/// the query indices depend on it, and an unchecked nonce is a free re-roll of
/// every query index at zero cost.
pub(super) fn emit_grinding_check(
    b: &mut LfmBuilder,
    // `seed` carries its own width, so an algebraic seed (ONE cell) needs no
    // change here.
    seed: super::edsl::WrapDigest,
    // The nonce as a FELT rather than as its two big-endian halves: the halves
    // are the byte hash's rendering of it, and the algebraic arm needs the value.
    nonce: Felt,
    factor: u8,
) {
    assert!(
        (1..=64).contains(&factor),
        "a grinding factor is in 1..=64 (grinding.rs:22-25), got {factor}"
    );

    if b.wrap_hash() == super::edsl::WrapHash::Poseidon1 {
        emit_p1_grinding_check(b, seed, nonce, factor);
        return;
    }
    let Some(byte_hash) = b.wrap_hash().byte_hash() else {
        emit_algebraic_grinding_check(b, seed, nonce, factor);
        return;
    };

    let nonce_halves = nonce_halves(b, nonce);
    let mut inner = ByteString::new();
    inner.push_const(&GRINDING_PREFIX);
    let mut seed_halves = Vec::with_capacity(8);
    for w in seed.iter() {
        seed_halves.extend_from_slice(&b.unpack(*w));
    }
    inner.push_halves(&seed_halves);
    inner.push_const(&[factor]);
    let inner_hash = inner.wrap_hash(b, byte_hash);

    let mut outer = ByteString::new();
    let mut inner_halves = Vec::with_capacity(8);
    for w in inner_hash.iter() {
        inner_halves.extend_from_slice(&b.unpack(*w));
    }
    outer.push_halves(&inner_halves);
    outer.push_halves(&nonce_halves);
    let digest = outer.wrap_hash(b, byte_hash);

    // The zero bits, as `(byte, bit-within-byte)` pairs of the big-endian run:
    // `factor / 8` whole leading bytes, then the top `factor % 8` bits of the
    // next one.
    let whole = factor as usize / 8;
    let rest = factor as usize % 8;
    let mut wanted: Vec<(usize, usize)> = Vec::with_capacity(factor as usize);
    for byte in 0..whole {
        wanted.extend((0..8).map(|bit| (byte, bit)));
    }
    wanted.extend((8 - rest..8).map(|bit| (whole, bit)));

    let lanes = b.unpack(digest[0]);
    let zero = b.felt_const(FE::zero());
    let mut decomposed: [Option<Vec<Bit>>; 2] = [None, None];
    for (byte, bit) in wanted {
        let lane = byte / 4;
        let bits = match &decomposed[lane] {
            Some(bits) => bits,
            None => {
                decomposed[lane] = Some(b.bit_dec(lanes[lane], 32));
                decomposed[lane].as_ref().expect("just decomposed")
            }
        };
        let v = Felt(bits[8 * (byte % 4) + bit].addr());
        b.assert_eq(v, zero);
    }
}

/// The POSEIDON1 arm of [`emit_grinding_check`]: `p1_commit::P1GrindDigest`'s
/// two width-8 permutations, emulated in their sparse form with the constant
/// input lanes folded and only the lanes read computed
/// ([`super::p1w16_emit::w8_permute_lanes`]: four for the inner digest, lane 0
/// of the outer), then the top `factor` bits of lane 0's canonical value.
///
/// The inner preimage is `PREFIX ‖ state ‖ factor` (41 bytes) read as 8-byte
/// big-endian felts: the prefix felt, the state's four lanes (a Poseidon1
/// digest serialises as its canonical lanes, so the 32 bytes ARE them), and
/// `factor` in the top byte of the sixth. The outer one is the inner digest's
/// four lanes and the nonce. The digest's first eight bytes are lane 0's
/// canonical value big-endian, so "below `2^(64 − g)`" is its top `g` bits zero.
fn emit_p1_grinding_check(
    b: &mut LfmBuilder,
    seed: super::edsl::WrapDigest,
    nonce: Felt,
    factor: u8,
) {
    use super::p1w16_emit::{Lane, w8_permute_lanes};

    assert_eq!(seed.len(), 1, "a Poseidon1 transcript state is ONE cell");
    let [s0, s1, s2, s3] = b.unpack(seed[0]);
    let prefix = FE::from(u64::from_be_bytes(GRINDING_PREFIX));
    let fac = FE::from(u64::from(factor) << 56);
    let (c, v) = (Lane::Const, Lane::Var);
    let z = FE::zero();
    let inner = w8_permute_lanes(
        b,
        [c(prefix), v(s0), v(s1), v(s2), v(s3), c(fac), c(z), c(z)],
        4,
    );
    let outer = w8_permute_lanes(
        b,
        [
            v(inner[0]),
            v(inner[1]),
            v(inner[2]),
            v(inner[3]),
            v(nonce),
            c(z),
            c(z),
            c(z),
        ],
        1,
    );
    let zero = b.felt_const(FE::zero());
    let bits = b.bit_dec(outer[0], 64);
    for bit in &bits[64 - factor as usize..] {
        b.assert_eq(Felt(bit.addr()), zero);
    }
}

fn emit_algebraic_grinding_check(
    b: &mut LfmBuilder,
    seed: super::edsl::WrapDigest,
    nonce: Felt,
    factor: u8,
) {
    use super::algebraic_commit::{felts_from_bytes, single_block_leaf_cells};

    assert_eq!(seed.len(), 1, "an algebraic transcript state is ONE cell");

    // ---- inner: H(PREFIX ‖ seed ‖ factor), 41 bytes → six felts, one block.
    // The seed's 32 bytes are left ZERO here: those four felts are machine
    // cells, and leaving them zero is what lets the asserts below prove the
    // constants occupy the other two slots and nothing else.
    let mut inner_bytes = [0u8; 41];
    inner_bytes[..GRINDING_PREFIX.len()].copy_from_slice(&GRINDING_PREFIX);
    inner_bytes[40] = factor;
    let inner_felts = felts_from_bytes(&inner_bytes);
    assert_eq!(inner_felts.len(), 6, "41 bytes is six big-endian groups");
    assert_eq!(
        &inner_felts[1..5],
        &[FE::zero(); 4],
        "the seed must occupy felts 1..5 exactly, or the packs below are wrong"
    );
    let inner_cells = single_block_leaf_cells(&inner_felts);
    assert_eq!(
        inner_cells[0],
        [inner_felts[0], FE::zero(), FE::zero(), FE::zero()],
        "rate cell 0 must carry the prefix felt and three seed felts"
    );
    assert_eq!(
        inner_cells[1],
        [FE::zero(), inner_felts[5], FE::zero(), FE::zero()],
        "rate cell 1 must carry the fourth seed felt then the factor felt"
    );

    let s = b.unpack(seed[0]);
    let zero = b.felt_const(FE::zero());
    let prefix = b.felt_const(inner_felts[0]);
    let factor_felt = b.felt_const(inner_felts[5]);
    let inner_rate0 = b.pack_word([prefix, s[0], s[1], s[2]]);
    let inner_rate1 = b.pack_word([s[3], factor_felt, zero, zero]);
    let inner_cap = b.digest_const(inner_cells[2]);
    let inner = b.permute([inner_rate0, inner_rate1, inner_cap.as_cell()])[0];

    // ---- outer: H(inner ‖ nonce_be), 40 bytes → five felts, one block.
    // ★ The inner digest cell IS rate cell 0 — its four lanes are felts 0..4 of
    // this preimage — so nothing repacks it.
    let outer_felts = felts_from_bytes(&[0u8; 40]);
    assert_eq!(outer_felts.len(), 5, "40 bytes is five big-endian groups");
    let outer_cells = single_block_leaf_cells(&outer_felts);
    assert_eq!(
        outer_cells[1],
        [FE::zero(); 4],
        "the nonce must be felt 4, i.e. lane 0 of rate cell 1"
    );
    let outer_rate1 = b.pack_word([nonce, zero, zero, zero]);
    let outer_cap = b.digest_const(outer_cells[2]);
    let digest = b.permute([inner, outer_rate1, outer_cap.as_cell()])[0];

    // ---- the check: the first eight BIG-endian bytes of the digest, read as a
    // `u64`, must be below `2^(64 − factor)`. Those eight bytes are lane 0's
    // canonical `u64` (`cell_to_bytes` writes lane 0 first), so this is "the top
    // `factor` bits of lane 0 are zero" — and `bit_dec` enforces canonicity as
    // part of the row, which is exactly the `canonical()` the host applies.
    let [lane0, _, _, _] = b.unpack(digest);
    let bits = b.bit_dec(lane0, 64);
    for bit in bits.iter().rev().take(factor as usize) {
        b.assert_eq(Felt(bit.addr()), zero);
    }
}

/// Encode the nonce as big-endian bytes using `felt_be_halves`. The transcript reads each half
/// little-endian, so the high word comes first and both words are byte-swapped.
pub(super) fn nonce_halves(b: &mut LfmBuilder, nonce: Felt) -> [Felt; 2] {
    super::transcript_replay::felt_be_halves(b, nonce)
}
