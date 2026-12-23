//! The transcript pieces the W-LFM emitters share with the retired epoch replay: a
//! commitment root's cells ([`RootCells`]) and the grinding-nonce check
//! ([`emit_grinding_check`]).

use crate::tables::types::FE;

#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
use super::builder::Bit;
use super::builder::{Felt, LfmBuilder};
use super::layout::b3l::DIGEST_WORDS;
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
use super::transcript_replay::ByteString;
use super::transcript_replay::TranscriptReplay;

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
    pub fn words_per_root(_b: &LfmBuilder) -> u32 {
        DIGEST_WORDS as u32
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

    /// Serialize a root as its canonical byte halves, on both hash arms.
    pub fn byte_halves(&self, _b: &mut LfmBuilder) -> Vec<Felt> {
        self.lanes_flat()
    }

    /// Flatten lanes in the configured order. A byte hash yields `u32` halves and an algebraic hash
    /// yields whole felts. For absorption use [`RootCells::absorb`].
    pub fn lanes_flat(&self) -> Vec<Felt> {
        self.lanes.iter().flatten().copied().collect()
    }

    /// Intern roots that depend only on proof options. A per-proof
    /// root in program text would change program identity with each proof.
    pub fn constant(b: &mut LfmBuilder, root: &[u8; 4 * 4 * DIGEST_WORDS]) -> Self {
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
/// Two hashes: the inner hash over `PREFIX ‖ state ‖ factor` (41 bytes) and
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
#[cfg(test)]
pub(super) fn emit_grinding_check(
    b: &mut LfmBuilder,
    // The transcript state: two words.
    seed: super::edsl::WrapDigest,
    nonce: Felt,
    factor: u8,
) {
    emit_grinding_check_live(b, seed, nonce, factor, None)
}

/// [`emit_grinding_check`] under a liveness cell (route 2's inert-capable body): each wanted
/// zero bit is multiplied by `live` before its assertion, so an inert body's nonce is not a
/// refusal; with `None` the emission is the native one.
pub(super) fn emit_grinding_check_live(
    b: &mut LfmBuilder,
    seed: super::edsl::WrapDigest,
    nonce: Felt,
    factor: u8,
    live: Option<Felt>,
) {
    // The 160-bit suite (BLAKE2b) keeps the emitter's own form; the value-blind body is BLAKE3.
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    return legacy_emit_grinding_check_live(b, seed, nonce, factor, live);
    #[allow(unreachable_code)]
    {
        assert_eq!(seed.len(), 2, "a BLAKE3 digest is two words");
        let words: [super::builder::Cell; 2] = core::array::from_fn(|i| seed[i]);
        kc_body::epoch::emit_grinding_check(b, &GRINDING_PREFIX, words, nonce, factor, factor, live)
    }
}

/// Encode the nonce as big-endian bytes using `felt_be_halves`. The transcript reads each half
/// little-endian, so the high word comes first and both words are byte-swapped.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
pub(super) fn nonce_halves(b: &mut LfmBuilder, nonce: Felt) -> [Felt; 2] {
    super::transcript_replay::felt_be_halves(b, nonce)
}

/// The pre-port emitter: the 160-bit suite's (BLAKE2b) form, and the stage-2 test oracle.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn legacy_emit_grinding_check_live(
    b: &mut LfmBuilder,
    seed: super::edsl::WrapDigest,
    nonce: Felt,
    factor: u8,
    live: Option<Felt>,
) {
    assert!(
        (1..=64).contains(&factor),
        "a grinding factor is in 1..=64 (grinding.rs:22-25), got {factor}"
    );

    let nonce_halves = nonce_halves(b, nonce);
    let mut inner = ByteString::new();
    inner.push_const(&GRINDING_PREFIX);
    let mut seed_halves = Vec::with_capacity(8);
    for w in seed.iter() {
        seed_halves.extend_from_slice(&b.unpack(*w));
    }
    inner.push_halves(&seed_halves);
    inner.push_const(&[factor]);
    let inner_hash = inner.wrap_hash(b);

    let mut outer = ByteString::new();
    let mut inner_halves = Vec::with_capacity(8);
    for w in inner_hash.iter() {
        inner_halves.extend_from_slice(&b.unpack(*w));
    }
    outer.push_halves(&inner_halves);
    outer.push_halves(&nonce_halves);
    let digest = outer.wrap_hash(b);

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
        let v = match live {
            Some(l) => b.mul(v, l),
            None => v,
        };
        b.assert_eq(v, zero);
    }
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;

    /// The ported grinding check is the pre-port one instruction for instruction and scope mark
    /// for scope mark, at whole-byte and partial-byte factors, with and without a liveness cell,
    /// on interned and uniform builders.
    #[test]
    fn ported_grinding_check_matches_the_legacy_one() {
        use super::super::builder::census_hook;
        for uniform in [false, true] {
            for factor in [1u8, 8, 13, 40] {
                for live in [false, true] {
                    let run = |legacy: bool| {
                        census_hook::ON.with(|o| o.set(true));
                        census_hook::N.with(|n| n.set(0));
                        census_hook::MARKS.with(|m| m.borrow_mut().clear());
                        let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                        let w: Vec<super::super::builder::Cell> = (0..2u64)
                            .map(|i| b.digest_lit([FE::from(3 + i); 4]).as_cell())
                            .collect();
                        let seed = super::super::edsl::WrapDigest::from_cells(&w);
                        let nonce = b.felt_lit(FE::from(99u64));
                        let l = live.then(|| b.felt_lit(FE::from(1u64)));
                        if legacy {
                            legacy_emit_grinding_check_live(&mut b, seed, nonce, factor, l);
                        } else {
                            emit_grinding_check_live(&mut b, seed, nonce, factor, l);
                        }
                        census_hook::ON.with(|o| o.set(false));
                        let marks =
                            census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                        format!("{:?} {:?}", b.instrs(), marks)
                    };
                    assert_eq!(
                        run(true),
                        run(false),
                        "uniform {uniform} factor {factor} live {live}"
                    );
                }
            }
        }
    }
}
