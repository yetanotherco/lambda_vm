//! eDSL libraries: transcript, Merkle and FRI expressed as ordinary Rust
//! that *emits instructions*. Host-side `for` loops unroll — nothing
//! loop-shaped reaches the machine; shapes (path depths, query counts,
//! domain parameters) are compile-time constants of the emitted program.
//!
//! Every hash here is BLAKE3: Merkle leaves, parents and walks over
//! [`WrapDigest`]s, and the byte transcript in `transcript_replay`.

use crate::tables::types::FE;

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};

/// Arena words one commitment DIGEST occupies: two, a byte hash's 32 bytes.
/// The single definition of that stride.
pub fn digest_words(_b: &LfmBuilder) -> u32 {
    2
}

/// Read one commitment digest out of an arena at `base`, consuming
/// [`digest_words`] words.
pub fn hint_digest(b: &mut LfmBuilder, arena: super::instr::ArenaId, base: u32) -> WrapDigest {
    let cells: Vec<Cell> = (0..digest_words(b))
        .map(|i| b.hint_word(arena, base + i))
        .collect();
    WrapDigest::from_cells(&cells)
}

// ===================== production BLAKE3 Merkle =====================

/// A 32-byte digest as it lives in the machine: two words of four `u32` halves
/// each, half `h` carrying digest bytes `4h..4h+4`. `Blake3Chain`'s digest is
/// `out[0..8]` little-endian, so digest byte `j` is byte `j % 4` of half
/// `j / 4`.
/// The largest number of cells any wrap digest occupies — two, for the byte
/// hashes' 32 bytes.
pub const MAX_DIGEST_CELLS: usize = 2;

/// A commitment digest as it lives in the machine, carrying its own WIDTH.
///
/// ★ **The width is data, not a constant, and that is the whole point.** A byte
/// hash's digest is 32 bytes — two words of four `u32` halves. An **algebraic**
/// hash's digest is four field elements: **ONE cell**. Both flow through the
/// same walks, comparisons and openings, so the shape travels with the value
/// rather than being written into every call site.
///
/// Before this, the type was `[Cell; 2]` and five root comparisons plus two
/// Merkle walks each spelled the count out as `d[0]`, `d[1]`. Those are the
/// sites a one-cell digest would have silently half-worked at.
///
/// Derefs to `[Cell]`, so `d[0]`, `d.len()` and `d.iter()` keep working and the
/// forty-odd sites that only carry a digest around are untouched.
#[derive(Debug, Clone, Copy)]
pub struct WrapDigest {
    cells: [Cell; MAX_DIGEST_CELLS],
    len: u8,
}

impl WrapDigest {
    /// A two-cell digest — the byte hashes' 32 bytes.
    pub fn from_pair(a: Cell, b: Cell) -> Self {
        WrapDigest {
            cells: [a, b],
            len: 2,
        }
    }

    /// A ONE-cell digest — an algebraic hash's four felts.
    ///
    /// The unused slot repeats the cell rather than holding a sentinel: nothing
    /// reads past `len`, and a repeated handle cannot be mistaken for a real
    /// second word the way a zero cell could.
    pub fn from_cell(c: Cell) -> Self {
        WrapDigest {
            cells: [c, c],
            len: 1,
        }
    }

    /// A digest of the same width as `cells`, from a slice.
    ///
    /// Used by the Merkle walks, which rebuild a digest cell by cell after
    /// selecting each against its sibling on the level's bit.
    pub fn from_cells(cells: &[Cell]) -> Self {
        assert!(
            (1..=MAX_DIGEST_CELLS).contains(&cells.len()),
            "a digest is one or two cells, got {}",
            cells.len()
        );
        let mut out = [cells[0]; MAX_DIGEST_CELLS];
        out[..cells.len()].copy_from_slice(cells);
        WrapDigest {
            cells: out,
            len: cells.len() as u8,
        }
    }

    /// The cells this digest actually occupies.
    pub fn cells(&self) -> &[Cell] {
        &self.cells[..self.len as usize]
    }
}

impl core::ops::Deref for WrapDigest {
    type Target = [Cell];
    fn deref(&self) -> &[Cell] {
        self.cells()
    }
}

/// A 32-byte BLAKE3 digest. See [`WrapDigest`].
pub type Blake3Digest = WrapDigest;

/// Halves in a 32-byte digest.
pub const DIGEST_HALVES: usize = 8;

/// The eight halves of a BYTE digest, ready to be streamed into another hash.
///
/// ⛔ **NOT hash-agnostic, whatever an earlier version of this comment said.**
/// It indexes `d[1]`, and an algebraic `WrapDigest` is ONE cell whose second
/// slot REPEATS the first ([`WrapDigest::from_cell`]) — so on that arm this
/// would return `lo ‖ lo`: eight plausible halves, four of them a duplicate,
/// with nothing to notice. The assert below is what makes that loud instead.
///
/// ✓ VERIFIED unreachable on the algebraic arm today: the only caller is
/// `parent_stream`, inside [`WrapHash::hash_pair`]'s `Some(byte_hash)` arm. The
/// assert is for the NEXT caller, since the stale claim is exactly what would
/// invite one. The felt view of an algebraic digest is
/// `epoch::RootCells::byte_halves`, which renders each felt big-endian rather
/// than pretending the cells are `u32` lanes.
pub fn digest_halves(b: &mut LfmBuilder, d: WrapDigest) -> [Felt; DIGEST_HALVES] {
    assert_eq!(
        d.cells().len(),
        DIGEST_HALVES / 4,
        "digest_halves is the BYTE digest's view; an algebraic digest's felts \
         are not `u32` halves and go through RootCells::byte_halves"
    );
    let lo = b.unpack(d[0]);
    let hi = b.unpack(d[1]);
    core::array::from_fn(|h| if h < 4 { lo[h] } else { hi[h - 4] })
}

/// The byte stream a Merkle LEAF hashes, and the shape it covers.
///
/// Split out of [`WrapHash::leaf_hash`] so the group's boundary is explicit
/// data rather than a length the hash call happens to receive: the batched
/// (mixed-height, per-matrix) leaf the MMCS lane needs adds a header to
/// exactly this, and can do so without re-cutting the emitter.
///
/// Every element is a base field element rendered as its canonical `u64` in
/// BIG-endian bytes (`FieldElement<GoldilocksField>::stream_bytes`), so each
/// costs one [`super::transcript_replay::felt_be_halves`]: one `LFM_BITDEC` row
/// and 64 `LFM_BALU` rows. The byte content is the hash's input and is
/// identical under both wrap hashes — only the framing above it differs.
pub fn leaf_stream(b: &mut LfmBuilder, values: &[Felt]) -> (Vec<Felt>, usize) {
    use super::keccak_host::BYTES_PER_HALF;
    use super::transcript_replay::felt_be_halves;

    assert!(!values.is_empty(), "a leaf covers at least one column");
    let mut stream = Vec::with_capacity(2 * values.len());
    for v in values {
        stream.extend(felt_be_halves(b, *v));
    }
    let len_bytes = BYTES_PER_HALF * stream.len();
    (stream, len_bytes)
}

/// The 16 halves a BYTE-hash Merkle PARENT hashes: `left ‖ right`, 64 bytes.
///
/// ⛔ **Byte arms only, and this doc used to say "hash-agnostic".** It is
/// reached solely from [`WrapHash::hash_pair`]'s `Some(byte_hash)` arm, and it
/// goes through [`digest_halves`], which is the byte digest's view — a
/// one-cell digest has no `u32` halves to stream.
///
/// `hash_new_parent` streams the two 32-byte nodes with no domain separation
/// and no ordering flag: one BLAKE3 compression (exactly one 64-byte block).
fn parent_stream(b: &mut LfmBuilder, left: WrapDigest, right: WrapDigest) -> Vec<Felt> {
    let left_halves = digest_halves(b, left);
    let right_halves = digest_halves(b, right);
    let mut stream = Vec::with_capacity(2 * DIGEST_HALVES);
    stream.extend(left_halves);
    stream.extend(right_halves);
    stream
}

// ===================== the wrap's commitment hash =====================

/// Which byte hash the wrap's commitment layer runs: BLAKE3, the one hash the
/// recursion VM proves with.
///
/// The construction layer below — leaves, parents, path walks, whole-tree
/// builds — dispatches only at the two places a hash actually appears: hashing
/// a byte stream, and hashing a 64-byte parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WrapHash {
    #[default]
    Blake3,
}

impl WrapHash {
    /// This configuration's byte-stream hash.
    pub const fn byte_hash(self) -> ByteWrapHash {
        match self {
            WrapHash::Blake3 => ByteWrapHash::Blake3,
        }
    }

    /// The Merkle LEAF hash of a row pair, in the production commitment layout.
    ///
    /// See [`leaf_stream`] for what the bytes are and what they cost; this adds
    /// only the hash.
    pub fn leaf_hash(self, b: &mut LfmBuilder, values: &[Felt]) -> WrapDigest {
        match self.byte_hash() {
            ByteWrapHash::Blake3 if b.b3_lean() => {
                assert!(!values.is_empty(), "a leaf covers at least one column");
                b3_felt_chain(b, ChainStart::Iv, 0, values, 8 * values.len())
            }
            h => {
                let (stream, len_bytes) = leaf_stream(b, values);
                h.hash_bytes(b, &stream, len_bytes)
            }
        }
    }

    /// The production Merkle PARENT hash: `hash(left ‖ right)`.
    ///
    /// One invocation — 64 bytes IS exactly one BLAKE3 block, built through `parent_stream`
    /// (or as the lean block's four lanes). This is the step
    /// [`WrapHash::merkle_walk`] performs once per level after its `Select`, and
    /// the step a whole-tree build performs once per internal node with no
    /// `Select` at all: a tree's child ORDER is known when the program is
    /// emitted. Keeping the two callers on one primitive is what makes "the walk
    /// and the build hash the same way" a property of the code.
    pub fn hash_pair(self, b: &mut LfmBuilder, left: WrapDigest, right: WrapDigest) -> WrapDigest {
        match self.byte_hash() {
            ByteWrapHash::Blake3 if b.b3_lean() => {
                // One block, the two digests' four words as they stand: no
                // `Unpack` or `Pack`, the head range-checks every lane.
                let (out, _) = b3_lean_compress(
                    b,
                    ChainStart::Iv,
                    super::builder::B3Block::Lanes([left[0], left[1], right[0], right[1]]),
                    (2 * COMMITMENT_BYTES) as u32,
                    super::blake3::chain::FLAGS_ONE_BLOCK,
                    false,
                );
                WrapDigest::from_pair(out[0], out[1])
            }
            h => {
                let stream = parent_stream(b, left, right);
                h.hash_bytes(b, &stream, 2 * COMMITMENT_BYTES)
            }
        }
    }

    /// Walk one Merkle authentication path under the production hash.
    ///
    /// `bits` are the leaf index low-to-high, level 0 first; `bit = 0` means the
    /// current node is the LEFT child, matching
    /// `verify_merkle_path_from_leaf_hash` (`index % 2 == 0 ⇒ hash(current,
    /// sibling)`). Per level: two `Select`s (a digest is two words and both must
    /// swap on the same bit), four `Unpack`s and one hash invocation.
    ///
    /// A loop over the siblings it is given, with no arity or height assumption
    /// beyond the one-sibling-per-level assert — deliberately, so a batched path
    /// that injects at mixed heights extends this rather than replacing it.
    pub fn merkle_walk(
        self,
        b: &mut LfmBuilder,
        leaf: WrapDigest,
        bits: &[Bit],
        siblings: &[WrapDigest],
    ) -> WrapDigest {
        assert_eq!(bits.len(), siblings.len(), "one sibling per level");
        let mut current = leaf;
        for (bit, sibling) in bits.iter().zip(siblings) {
            // ★ EVERY cell of the digest swaps on the SAME bit — a loop rather
            // than two hard-coded halves.
            debug_assert_eq!(
                current.len(),
                sibling.len(),
                "a node and its sibling must be the same width"
            );
            let mut left = [current[0]; MAX_DIGEST_CELLS];
            let mut right = [current[0]; MAX_DIGEST_CELLS];
            for k in 0..current.len() {
                let (l, r) = b.select(*bit, current[k], sibling[k]);
                left[k] = l;
                right[k] = r;
            }
            let n = current.len();
            current = self.hash_pair(
                b,
                WrapDigest::from_cells(&left[..n]),
                WrapDigest::from_cells(&right[..n]),
            );
        }
        current
    }

    /// Build a whole Merkle TREE bottom-up and return its root.
    ///
    /// The counterpart of [`WrapHash::merkle_walk`]: the walk authenticates ONE
    /// leaf against a root it is given, this CONSTRUCTS the root from every
    /// leaf. A derivation needs the second — there is no root to authenticate
    /// against, producing it is the point. Cost is `leaves − 1` parent hashes.
    ///
    /// `MerkleTree::build_from_hashed_leaves` runs `complete_until_power_of_two`
    /// first, which pads by REPEATING the last leaf. This asserts a power of two
    /// instead of emitting that padding: leaf counts here are shape (an LDE row
    /// count over `ROWS_PER_LEAF`), so a non-power-of-two is a caller bug, and
    /// emitting duplicate-leaf padding no production commitment can reach would
    /// be dead program text.
    pub fn merkle_tree_root(self, b: &mut LfmBuilder, leaves: &[WrapDigest]) -> WrapDigest {
        assert!(!leaves.is_empty(), "a tree has at least one leaf");
        assert!(
            leaves.len().is_power_of_two(),
            "leaf counts are shape and must be a power of two; production would \
             pad by repeating the last leaf and no caller here needs that"
        );
        let mut level = leaves.to_vec();
        while level.len() > 1 {
            level = level
                .chunks_exact(2)
                .map(|pair| self.hash_pair(b, pair[0], pair[1]))
                .collect();
        }
        level[0]
    }
}

/// Bytes in a commitment / Merkle node.
pub const COMMITMENT_BYTES: usize = 32;

/// Assert two words are equal, lane by lane (2 unpacks + 4 lowered asserts).
pub fn assert_word_eq(b: &mut LfmBuilder, x: Cell, y: Cell) {
    let yl = b.unpack(y);
    assert_word_eq_lanes(b, x, &yl);
}

/// Assert a word equals four already-unpacked lanes (hoist the reference
/// word's unpack out of a loop — e.g. one root compared per query).
/// ★ Assert a whole DIGEST equals a root's lanes — the digest-shaped form of
/// [`assert_word_eq_lanes`].
///
/// Five sites used to spell this as two indexed calls, `root[0]`/`root[1]`,
/// which writes the digest's cell COUNT into every one of them. Looping here
/// concentrates that count in one place, so a digest of a different width
/// (an algebraic root is ONE cell of four felts, not two of 32 bytes) changes
/// this function rather than five call sites.
///
/// Behaviour is identical for a two-cell digest; this is a refactor, not a
/// change, and the gates that covered those five sites still cover it.
pub fn assert_digest_eq_lanes(b: &mut LfmBuilder, d: WrapDigest, lanes: &[[Felt; 4]]) {
    assert_eq!(
        d.len(),
        lanes.len(),
        "a digest and the lanes it is compared against must have the same width"
    );
    for (cell, word) in d.iter().zip(lanes.iter()) {
        assert_word_eq_lanes(b, *cell, word);
    }
}

pub fn assert_word_eq_lanes(b: &mut LfmBuilder, x: Cell, y_lanes: &[Felt; 4]) {
    let xl = b.unpack(x);
    for i in 0..4 {
        b.assert_eq(xl[i], y_lanes[i]);
    }
}

/// `scale · Π factors[i]^{bits[i]}` — one Select + one Mul per bit. Used to
/// derive domain points (and their inverses) from query-index bits; the
/// factors are program constants, so nothing here touches an arena.
pub fn pow_bits(b: &mut LfmBuilder, bits: &[Bit], factors: &[FE], scale: FE) -> Felt {
    assert_eq!(bits.len(), factors.len());
    let mut acc = b.felt_const(scale);
    for (bit, factor) in bits.iter().zip(factors) {
        let one = b.felt_const(FE::one());
        let f = b.felt_const(*factor);
        let (chosen, _) = b.select(*bit, one.as_cell(), f.as_cell());
        acc = b.mul(acc, Felt(chosen.0));
    }
    acc
}

/// `Σ_i coeffs[i]·α^i` over ext, coeffs given low-to-high (base cells are
/// valid ext operands). One `MulAdd` per coefficient — the Horner shape.
pub fn horner_ext(b: &mut LfmBuilder, alpha: Ext, coeffs_low_to_high: &[Ext]) -> Ext {
    let mut iter = coeffs_low_to_high.iter().rev();
    let mut acc = *iter.next().expect("at least one coefficient");
    for c in iter {
        acc = b.emul_add(acc, alpha, *c);
    }
    acc
}

/// One unnormalized FRI fold — our production convention exactly:
/// `(lo + hi) + inv_x·ζ·(lo − hi)` (the missing ½ is absorbed into the
/// terminal polynomial).
pub fn fri_fold(b: &mut LfmBuilder, lo: Ext, hi: Ext, zeta: Ext, inv_x: Felt) -> Ext {
    let sum = b.eadd(lo, hi);
    let diff = b.esub(lo, hi);
    let zd = b.emul(zeta, diff);
    let scaled = b.emul_base(zd, inv_x);
    b.eadd(sum, scaled)
}

/// A configuration that hashes a BYTE STREAM — the two incumbents, and only
/// them.
///
/// ★ It exists so that "this hash has a 32-byte digest" is a TYPE rather than a
/// runtime check. [`WrapHash::byte_hash`] is the only way in, and it cannot
/// produce one from an algebraic configuration — so the byte-stream
/// constructions below are unreachable from the algebraic path by construction,
/// which is what let the emit-time panic that used to guard them be deleted
/// rather than retained.
///
/// The Merkle constructions (`leaf_hash`, `hash_pair`, `merkle_walk`) stay on
/// [`WrapHash`] and are NOT split, because they are shape-generic: they take and
/// return [`WrapDigest`], which carries its own width. Only the byte-STREAM
/// entries have no algebraic meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteWrapHash {
    Blake3,
}

impl ByteWrapHash {
    /// The hash of a byte stream supplied as `u32`-half felts.
    ///
    /// Four bytes per felt, little-endian ([`super::keccak_host::pack_stream`]):
    /// a BLAKE3 message word is itself a little-endian `u32` of four
    /// consecutive message bytes. 64-byte blocks with zero padding and an
    /// explicit `block_len`.
    pub fn hash_bytes(self, b: &mut LfmBuilder, stream: &[Felt], len_bytes: usize) -> WrapDigest {
        match self {
            ByteWrapHash::Blake3 => {
                let d = blake3_256(b, stream, len_bytes);
                WrapDigest::from_pair(d[0], d[1])
            }
        }
    }

    /// [`ByteWrapHash::hash_bytes`] returning BOTH the digest and its byte-REVERSED
    /// form — what `DefaultTranscript::sample()` returns and re-absorbs.
    ///
    /// Free: the bus recomposes each `u32` lane from four byte columns, so the
    /// reversal is a second `Linear` over the same columns
    /// (`layout::blake3::REV_ADDR0`).
    pub fn hash_bytes_with_rev(
        self,
        b: &mut LfmBuilder,
        stream: &[Felt],
        len_bytes: usize,
    ) -> (WrapDigest, [Cell; 2]) {
        match self {
            ByteWrapHash::Blake3 => {
                let (d, rev) = blake3_256_with_rev(b, stream, len_bytes);
                (WrapDigest::from_pair(d[0], d[1]), rev)
            }
        }
    }
}

// ============ the configured hash, as free functions ============
//
// Every construction below reads `b.wrap_hash()`. Call sites take no hash
// parameter.

/// [`ByteWrapHash::hash_bytes`] under a hash the CALLER has already established
/// is a byte hash.
///
/// ⚠ It takes the hash rather than reading `b.wrap_hash()`, and that asymmetry
/// with the other free functions here is deliberate: the rest are total over
/// every configuration, this one is not. A caller reaches it by matching on
/// [`WrapHash::byte_hash`].
pub fn wrap_hash_bytes(
    b: &mut LfmBuilder,
    h: ByteWrapHash,
    stream: &[Felt],
    len_bytes: usize,
) -> WrapDigest {
    h.hash_bytes(b, stream, len_bytes)
}

/// [`ByteWrapHash::hash_bytes_with_rev`], on the same terms as
/// [`wrap_hash_bytes`].
pub fn wrap_hash_bytes_with_rev(
    b: &mut LfmBuilder,
    h: ByteWrapHash,
    stream: &[Felt],
    len_bytes: usize,
) -> (WrapDigest, [Cell; 2]) {
    h.hash_bytes_with_rev(b, stream, len_bytes)
}

/// [`WrapHash::leaf_hash`] under the builder's configured hash.
pub fn wrap_leaf_hash(b: &mut LfmBuilder, values: &[Felt]) -> WrapDigest {
    let h = b.wrap_hash();
    h.leaf_hash(b, values)
}

/// [`WrapHash::hash_pair`] under the builder's configured hash.
pub fn wrap_hash_pair(b: &mut LfmBuilder, left: WrapDigest, right: WrapDigest) -> WrapDigest {
    let h = b.wrap_hash();
    h.hash_pair(b, left, right)
}

/// [`WrapHash::merkle_walk`] under the builder's configured hash.
pub fn wrap_merkle_walk(
    b: &mut LfmBuilder,
    leaf: WrapDigest,
    bits: &[Bit],
    siblings: &[WrapDigest],
) -> WrapDigest {
    let h = b.wrap_hash();
    h.merkle_walk(b, leaf, bits, siblings)
}

/// [`WrapHash::merkle_tree_root`] under the builder's configured hash.
pub fn wrap_merkle_tree_root(b: &mut LfmBuilder, leaves: &[WrapDigest]) -> WrapDigest {
    let h = b.wrap_hash();
    h.merkle_tree_root(b, leaves)
}

// ===================== small arithmetic predicates =====================

/// `1` if `x ≠ 0`, else `0`, for any field element `x`: three `LFM_BALU` rows,
/// nothing hinted and no bound on `x`.
///
/// `s = x·x`, `q = x / s`, `n = x·q`. `LFM_BALU` constrains a division as
/// `SEL_DIV·(B·OUT − A) = 0`, so the row for `q` reads `s·q = x`:
///
/// - `x ≠ 0`: then `s ≠ 0` (a field has no zero divisors), so `q = x / x² =
///   1 / x` is the only value that satisfies the row, and `n = x · (1 / x) = 1`;
/// - `x = 0`: then `s = 0·0 = 0` (the multiplication row forces it), the
///   division row reads `0·q = 0` and leaves `q` FREE, and `n = 0·q = 0`
///   whatever `q` is.
///
/// So `n` is determined in both cases although `q` is not, and it is `0` or `1`
/// by construction. The free quotient is harmless only because nothing but the
/// multiplication by `x` reads it: `q`'s cell is this function's own, freshly
/// allocated (the builder interns constants only, never an ALU row), and it is
/// not returned. The executor writes `0/0 = 1` there and never errors, because
/// numerator and denominator vanish together.
pub fn is_nonzero(b: &mut LfmBuilder, x: Felt) -> Bit {
    let s = b.mul(x, x);
    let q = b.div(x, s);
    Bit(b.mul(x, q).0)
}

/// `Σ_i 2^i · bits[i]`, bits low-to-high — the value a bit decomposition stands
/// for. Horner from the top: one `MulAdd` per bit after the first.
pub fn bits_to_felt(b: &mut LfmBuilder, bits: &[Bit]) -> Felt {
    let two = b.felt_const(FE::from(2u64));
    let mut iter = bits.iter().rev();
    let mut acc = iter.next().expect("at least one bit").as_felt();
    for bit in iter {
        acc = b.mul_add(acc, two, bit.as_felt());
    }
    acc
}

// ============================== Blake3Chain ==============================

/// `Blake3Chain` over a byte stream supplied as `u32`-half felts (four bytes
/// each, little-endian — see [`super::keccak_host::pack_stream`]): a BLAKE3
/// message word IS a little-endian `u32` of four consecutive message bytes.
///
/// Returns the 32-byte digest as two machine words. The digest is the
/// compression's output words 0 and 1 (`out[0..8]` little-endian), so reading it
/// costs nothing — and the CHAINING VALUE of the next block is those same two
/// words, which is why multi-block messages need no repacking between blocks.
///
/// Shapes are compile-time, as everywhere in this machine: `len_bytes` fixes the
/// block count, the `block_len` of the final block and the whole flag schedule,
/// all of which are emitted as interned program CONSTANTS. The schedule itself
/// is read from [`crypto::hash::blake3::chain`] rather than restated here — see
/// [`blake3_absorb_all`].
pub fn blake3_256(b: &mut LfmBuilder, stream: &[Felt], len_bytes: usize) -> Blake3Digest {
    blake3_absorb_all(b, stream, len_bytes, false).0
}

/// `Blake3Std` over `prefix ‖ rest`, where the `skip` 64-byte blocks of
/// `prefix` are already compressed into the chaining value `midstate`: the
/// chain resumes at block `skip`, and `stream` holds the halves of `rest` alone.
/// `len_bytes` is the WHOLE message's length, prefix included, because the flag
/// schedule (`CHUNK_START` on block 0 only, `CHUNK_END | ROOT` and the true
/// `block_len` on the last) is the whole message's.
///
/// The same function as [`blake3_256`] over the whole message, by the chain's
/// definition: every block after the first reads only the chaining value, its
/// own words and its own flags (`blake3_joint`'s midstate note). The midstate
/// must be a pure function of program constants: a chaining value the prover
/// could choose would free the chain's start.
pub fn blake3_256_resumed(
    b: &mut LfmBuilder,
    midstate: &[u32; 8],
    skip: usize,
    stream: &[Felt],
    len_bytes: usize,
) -> Blake3Digest {
    use super::blake3::chain::BLOCK_LEN;
    assert!(
        skip >= 1 && len_bytes > skip * BLOCK_LEN,
        "a resumed chain skips at least one block and leaves at least one"
    );
    let _ = b.felt_const(FE::zero());
    let h = midstate_words(b, midstate);
    blake3_chain_from(b, ChainStart::Words(h), skip, stream, len_bytes, false).0
}

/// A chaining value of program constants as its two interned words.
fn midstate_words(b: &mut LfmBuilder, cv: &[u32; 8]) -> [Cell; 2] {
    core::array::from_fn(|w| {
        b.digest_const(core::array::from_fn(|l| FE::from(u64::from(cv[4 * w + l]))))
            .as_cell()
    })
}

/// [`blake3_256_resumed`] over FELTS rather than their halves: `Blake3Std(
/// prefix ‖ values)`, each value its canonical eight big-endian bytes, the
/// prefix's `skip` blocks already the chaining value `midstate`. On a lean
/// builder the values enter as `Felts` blocks (no `BitDec` a value); otherwise
/// through [`leaf_stream`].
pub fn blake3_felts_resumed(
    b: &mut LfmBuilder,
    midstate: &[u32; 8],
    skip: usize,
    values: &[Felt],
) -> Blake3Digest {
    use super::blake3::chain::BLOCK_LEN;
    if b.b3_lean() {
        let _ = b.felt_const(FE::zero());
        let h = midstate_words(b, midstate);
        return b3_felt_chain(
            b,
            ChainStart::Words(h),
            skip,
            values,
            skip * BLOCK_LEN + 8 * values.len(),
        );
    }
    let (stream, len_bytes) = leaf_stream(b, values);
    blake3_256_resumed(b, midstate, skip, &stream, skip * BLOCK_LEN + len_bytes)
}

/// Where a BLAKE3 chain starts: BLAKE3's IV, or a chaining value held in two
/// words (constants: the IV interned, or a prefix's midstate).
#[derive(Clone, Copy)]
enum ChainStart {
    Iv,
    Words([Cell; 2]),
}

/// The lean tables' one compression of the chain: the chaining value (the IV
/// row reads none), the block, and the framing's `block_len` and flags.
fn b3_lean_compress(
    b: &mut LfmBuilder,
    cv: ChainStart,
    block: super::builder::B3Block,
    block_len: u32,
    flags: u32,
    want_rev: bool,
) -> ([Cell; 2], Option<[Cell; 2]>) {
    use super::builder::B3Cv;
    let cv = match cv {
        ChainStart::Iv => B3Cv::Iv,
        ChainStart::Words(w) => B3Cv::Words(w),
    };
    let block_len = u8::try_from(block_len).expect("a block is at most 64 bytes");
    let flags = u8::try_from(flags).expect("BLAKE3's flags are one byte");
    if want_rev {
        let (d, rev) = b.b3_compress_rev(cv, block, block_len, flags);
        (d, Some(rev))
    } else {
        (b.b3_compress(cv, block, block_len, flags), None)
    }
}

/// `Blake3Std` over `values`' canonical big-endian bytes from block `first`
/// of a `len_bytes`-byte message (the blocks before it already `start`), each
/// block eight felts as two `Felts` words on the lean tables — the head
/// renders and range-checks the bytes, so no `BitDec` is emitted. A block past
/// the values is zero felts: zero bytes, BLAKE3's own padding, under the
/// block's true `block_len`. Each felt is packed into its word by a `Pack`,
/// which receives it as a base token: a hinted value's upper lanes are pinned
/// to zero there.
fn b3_felt_chain(
    b: &mut LfmBuilder,
    start: ChainStart,
    first: usize,
    values: &[Felt],
    len_bytes: usize,
) -> Blake3Digest {
    use super::blake3::chain::{BLOCK_LEN, block_flags, block_len_of, num_blocks};
    use super::builder::B3Block;
    const FELTS_PER_BLOCK: usize = BLOCK_LEN / 8;
    assert_eq!(
        len_bytes - first * BLOCK_LEN,
        8 * values.len(),
        "the values are the message past the skipped blocks"
    );
    let zero = b.felt_const(FE::zero());
    let blocks = num_blocks(len_bytes);
    let mut cv = start;
    for block in first..blocks {
        let at = (block - first) * FELTS_PER_BLOCK;
        let felt = |k: usize| values.get(at + k).copied().unwrap_or(zero);
        let w0 = b.pack_word([felt(0), felt(1), felt(2), felt(3)]);
        let w1 = b.pack_word([felt(4), felt(5), felt(6), felt(7)]);
        let (out, _) = b3_lean_compress(
            b,
            cv,
            B3Block::Felts([w0, w1]),
            block_len_of(block, len_bytes),
            block_flags(block, blocks),
            false,
        );
        cv = ChainStart::Words(out);
    }
    match cv {
        ChainStart::Words([d0, d1]) => WrapDigest::from_pair(d0, d1),
        ChainStart::Iv => unreachable!("a chain compresses at least one block"),
    }
}

/// [`blake3_256`] returning BOTH digests — plain and byte-reversed — off the one
/// compression that produces them.
pub fn blake3_256_with_rev(
    b: &mut LfmBuilder,
    stream: &[Felt],
    len_bytes: usize,
) -> (Blake3Digest, [Cell; 2]) {
    let (digest, rev) = blake3_absorb_all(b, stream, len_bytes, true);
    (digest, rev.expect("requested"))
}

/// The `Blake3Chain` framing, emitted.
///
/// Three properties, each a place a port goes wrong silently, so each is
/// named:
///
/// - **No padding constants.** BLAKE3 zero-pads: a half past the message is
///   the shared zero cell, full stop.
/// - **`block_len` is data, not shape-implied.** The final block carries the
///   true byte count. Compile-time known, so it is an interned constant — but it
///   must be *emitted*.
/// - **Flags are a three-value schedule, not a constant.** First / interior /
///   last, with a single-block message carrying both ends at once
///   (`CHUNK_START | CHUNK_END | ROOT`), which is exactly the parent form.
///
/// ★ The schedule is [`chain::block_flags`] / [`chain::block_len_of`] /
/// [`chain::num_blocks`] — the host hasher's own, hoisted into `crypto` for
/// this caller. A second statement of "which block carries `CHUNK_START`" is the
/// single most likely way for an in-machine hash to differ from the host's by
/// one compression's flags, and that difference is a valid proof of the wrong
/// digest.
fn blake3_absorb_all(
    b: &mut LfmBuilder,
    stream: &[Felt],
    len_bytes: usize,
    want_rev: bool,
) -> (Blake3Digest, Option<[Cell; 2]>) {
    use super::blake3::BLAKE3_IV;

    // The zero cell first, then the IV: interning emits a `Const` at first use,
    // so this order is the program's (the chain's own lookup below is a hit).
    let _ = b.felt_const(FE::zero());
    if b.b3_lean() {
        // The lean IV row reads no chaining value: nothing to intern.
        return blake3_chain_from(b, ChainStart::Iv, 0, stream, len_bytes, want_rev);
    }
    // The initial chaining value: `BLAKE3_IV` as two interned constants. `h` is
    // `u32` words 0..8, so word 0 is `IV[0..4]` and word 1 is `IV[4..8]`.
    let iv_word = |b: &mut LfmBuilder, w: usize| -> Cell {
        b.digest_const(core::array::from_fn(|l| {
            FE::from(u64::from(BLAKE3_IV[4 * w + l]))
        }))
        .as_cell()
    };
    let h: [Cell; 2] = [iv_word(b, 0), iv_word(b, 1)];
    blake3_chain_from(b, ChainStart::Words(h), 0, stream, len_bytes, want_rev)
}

/// The chain of [`blake3_absorb_all`] from chaining value `h` at block
/// `first`: blocks `first..` of a `len_bytes`-byte message whose halves from
/// byte `64 · first` on are `stream`. At `first = 0` with `h` the IV it is the
/// whole message's chain, row for row.
fn blake3_chain_from(
    b: &mut LfmBuilder,
    start: ChainStart,
    first: usize,
    stream: &[Felt],
    len_bytes: usize,
    want_rev: bool,
) -> (Blake3Digest, Option<[Cell; 2]>) {
    use super::blake3::chain::{BLOCK_LEN, block_flags, block_len_of, num_blocks};
    use super::keccak_host::{BYTES_PER_HALF, num_stream_halves};

    assert_eq!(
        stream.len(),
        num_stream_halves(len_bytes - first * BLOCK_LEN),
        "stream must hold exactly ceil(len_bytes / 4) halves past the skipped blocks"
    );

    /// `u32` halves in one 64-byte BLAKE3 block: the message words `m[0..16]`.
    const HALVES_PER_BLOCK: usize = BLOCK_LEN / BYTES_PER_HALF; // 16
    /// Machine words the message occupies, four `u32` lanes each.
    const MESSAGE_WORDS: usize = HALVES_PER_BLOCK / 4; // 4

    let zero = b.felt_const(FE::zero());
    let blocks = num_blocks(len_bytes);
    let mut rev: Option<[Cell; 2]> = None;
    let lean = b.b3_lean();
    let mut cv = start;

    for block in first..blocks {
        // Half `h` of this block is half `(block − first) * 16 + h` of the
        // stream; both a block (64 bytes) and a half (4 bytes) divide evenly, so
        // the two indexings line up with no straddling. Halves past the message
        // are the zero cell — the zero padding, with nothing to splice.
        let message: [Cell; MESSAGE_WORDS] = core::array::from_fn(|w| {
            let lane = |l: usize| {
                let g = (block - first) * HALVES_PER_BLOCK + 4 * w + l;
                if g < stream.len() { stream[g] } else { zero }
            };
            b.pack_word([lane(0), lane(1), lane(2), lane(3)])
        });

        let last = block + 1 == blocks;
        if lean {
            // The lean tables' row: `block_len` and the flags are the row's
            // constants, the chaining value the IV or the last digest.
            let (out, rev_words) = b3_lean_compress(
                b,
                cv,
                super::builder::B3Block::Lanes(message),
                block_len_of(block, len_bytes),
                block_flags(block, blocks),
                last && want_rev,
            );
            if rev_words.is_some() {
                rev = rev_words;
            }
            cv = ChainStart::Words(out);
            continue;
        }
        let ChainStart::Words(h) = cv else {
            unreachable!("LFM_BLAKE3 reads its chaining value from two words")
        };

        // `(t_lo, t_hi, block_len, flags)`. `t = 0` at every block: the
        // construction is a single chunk that never ends (PA-PLAN §1.7, F1).
        let params = b
            .digest_const([
                FE::zero(),
                FE::zero(),
                FE::from(u64::from(block_len_of(block, len_bytes))),
                FE::from(u64::from(block_flags(block, blocks))),
            ])
            .as_cell();

        let out = if block + 1 == blocks && want_rev {
            let (out, rev_words) = b.blake3_compress_rev(h, message, params);
            rev = Some(rev_words);
            out
        } else {
            b.blake3_compress(h, message, params)
        };
        // The next block's chaining value is `out[0..8]` — output words 0 and 1
        // — and so is the digest when this was the last block. One and the same,
        // which is what the truncation to `[out[0], out[1]]` says.
        cv = ChainStart::Words([out[0], out[1]]);
    }

    match cv {
        ChainStart::Words([d0, d1]) => (WrapDigest::from_pair(d0, d1), rev),
        ChainStart::Iv => unreachable!("a chain compresses at least one block"),
    }
}
