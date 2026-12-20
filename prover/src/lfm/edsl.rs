//! eDSL libraries: transcript, Merkle and FRI expressed as ordinary Rust
//! that *emits instructions*. Host-side `for` loops unroll — nothing
//! loop-shaped reaches the machine; shapes (path depths, query counts,
//! domain parameters) are compile-time constants of the emitted program.
//!
//! Every hash here is BLAKE3: Merkle leaves, parents and walks over
//! [`WrapDigest`]s, and the byte transcript in `transcript_replay`.

use crate::tables::types::FE;

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};

/// Arena words one commitment DIGEST occupies: two, a byte hash's 32 bytes; three under
/// `blake2b-320`, a 40-byte node (`h'0..3`, `h'4..7`, and the tail `(h'8, h'9, 0, 0)`).
/// The single definition of that stride.
pub fn digest_words(_b: &LfmBuilder) -> u32 {
    NODE_WORDS as u32
}

/// Machine words one Merkle node / commitment occupies under this build's WHIR hash.
pub const NODE_WORDS: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES.div_ceil(16);

/// `u32` halves one node's bytes fill: 8 for 32 bytes, 10 for 40. A three-word node's last two
/// lanes are padding and are never hashed or absorbed.
pub const NODE_HALVES: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES / 4;

/// A node's byte halves, in stream order: every cell unpacked, then cut to the node's bytes when
/// the digest is a three-word (40-byte) node. A two-word digest gives its eight halves as before.
pub fn node_halves(b: &mut LfmBuilder, cells: &[Cell]) -> Vec<Felt> {
    let mut halves = Vec::with_capacity(4 * cells.len());
    for c in cells {
        halves.extend_from_slice(&b.unpack(*c));
    }
    if cells.len() == 3 {
        halves.truncate(10);
    }
    halves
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
pub const MAX_DIGEST_CELLS: usize = 3;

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
            cells: [a, b, b],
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
            cells: [c; MAX_DIGEST_CELLS],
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
            "a digest is one to three cells, got {}",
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

impl AsRef<[Cell]> for WrapDigest {
    fn as_ref(&self) -> &[Cell] {
        self.cells()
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

/// The byte stream a Merkle LEAF hashes, and the shape it covers.
///
/// The leaf hash itself takes the values as `Felts` blocks
/// ([`WrapHash::leaf_hash`]); this byte rendering is the same message for a
/// caller that needs it as halves. Every element is a base field element rendered as its canonical `u64` in
/// BIG-endian bytes (`FieldElement<GoldilocksField>::stream_bytes`), so each
/// costs one [`super::transcript_replay::felt_be_halves`]: one `LFM_BITDEC` row
/// and 64 `LFM_BALU` rows.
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
    /// The Merkle LEAF hash of a row pair, in the production commitment layout:
    /// the values' canonical big-endian bytes ([`leaf_stream`]'s message),
    /// eight a `Felts` block on the lean tables.
    pub fn leaf_hash(self, b: &mut LfmBuilder, values: &[Felt]) -> WrapDigest {
        assert!(!values.is_empty(), "a leaf covers at least one column");
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        {
            let o = blake2b_felts(b, B2_OUTLEN, None, values);
            return b2_digest(&o);
        }
        #[allow(unreachable_code)]
        {
            let d = kc_body::b3::felt_chain(b, kc_body::b3::Cv::Iv, 0, values, 8 * values.len());
            WrapDigest::from_pair(d[0], d[1])
        }
    }

    /// The production Merkle PARENT hash: `hash(left ‖ right)`.
    ///
    /// One invocation — 64 bytes IS exactly one BLAKE3 block, the lean block's
    /// four lanes. This is the step
    /// [`WrapHash::merkle_walk`] performs once per level after its `Select`, and
    /// the step a whole-tree build performs once per internal node with no
    /// `Select` at all: a tree's child ORDER is known when the program is
    /// emitted. Keeping the two callers on one primitive is what makes "the walk
    /// and the build hash the same way" a property of the code.
    pub fn hash_pair(self, b: &mut LfmBuilder, left: WrapDigest, right: WrapDigest) -> WrapDigest {
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        {
            blake2b_pair(b, &left, &right)
        }
        // One block, the two digests' four words as they stand: no `Unpack`
        // or `Pack`, the head range-checks every lane.
        #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
        {
            let out = kc_body::b3::hash_pair(
                b,
                [left[0], left[1]],
                [right[0], right[1]],
                (2 * COMMITMENT_BYTES) as u32,
            );
            WrapDigest::from_pair(out[0], out[1])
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
        let _cs = super::builder::census_hook::Scope::new("merkle_walk");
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
        let _cs = super::builder::census_hook::Scope::new("merkle_tree_root");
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
    // The factors and the scale are left to the pool ([`kc_body::ConstUse::Pool`]), as before.
    use kc_body::ConstUse::Pool;
    kc_body::b3::pow_bits(b, bits, factors.iter().map(|f| Pool(*f)), Pool(scale))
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

// ============ the configured hash, as free functions ============
//
// Every construction below reads `b.wrap_hash()`. Call sites take no hash
// parameter.

/// The hash of a byte stream supplied as `u32`-half felts: four bytes per
/// felt, little-endian ([`super::keccak_host::pack_stream`]), 64-byte blocks
/// with zero padding and an explicit `block_len` ([`blake3_256`]).
pub fn wrap_hash_bytes(b: &mut LfmBuilder, stream: &[Felt], len_bytes: usize) -> WrapDigest {
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    return b2_digest32(&blake2b_bytes(b, B2_OUTLEN, stream, len_bytes, false));
    #[allow(unreachable_code)]
    blake3_256(b, stream, len_bytes)
}

/// [`wrap_hash_bytes`] at the node width: the binding state a statement publishes
/// (`multilinear::whir_hash::sponge_state`). Under a 40-byte BLAKE2b output the whole digest,
/// three words (the third the tail `(h'8, h'9, 0, 0)`); otherwise [`wrap_hash_bytes`] itself.
pub fn wrap_hash_bytes_wide(b: &mut LfmBuilder, stream: &[Felt], len_bytes: usize) -> WrapDigest {
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    return b2_digest(&blake2b_bytes(b, B2_OUTLEN, stream, len_bytes, false));
    #[allow(unreachable_code)]
    wrap_hash_bytes(b, stream, len_bytes)
}

/// [`wrap_hash_bytes`] returning BOTH the digest and its byte-REVERSED form —
/// what `DefaultTranscript::sample()` returns and re-absorbs. Free on the bus:
/// the lean head relabels the digest's bytes.
pub fn wrap_hash_bytes_with_rev(
    b: &mut LfmBuilder,
    stream: &[Felt],
    len_bytes: usize,
) -> (WrapDigest, [Cell; 2]) {
    let (d, rev, _carry) = wrap_squeeze(b, stream, len_bytes);
    (d, rev)
}

/// One transcript squeeze over a byte stream: the first 32 digest bytes (two words), their
/// reversal, and under `blake2b-320` the carried tail word `(h'8, h'9, 0, 0)`: the 8 bytes
/// `Blake2b320Sponge` opens the next absorption with.
pub fn wrap_squeeze(
    b: &mut LfmBuilder,
    stream: &[Felt],
    len_bytes: usize,
) -> (WrapDigest, [Cell; 2], Option<Cell>) {
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        let o = blake2b_bytes(b, B2_OUTLEN, stream, len_bytes, true);
        return (b2_digest32(&o), o.rev.expect("requested"), o.tail);
    }
    #[allow(unreachable_code)]
    {
        let (d, rev) = blake3_256_with_rev(b, stream, len_bytes);
        (d, rev, None)
    }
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
    kc_body::tr::is_nonzero(b, x)
}

/// `Σ_i 2^i · bits[i]`, bits low-to-high — the value a bit decomposition stands
/// for. Horner from the top: one `MulAdd` per bit after the first.
pub fn bits_to_felt(b: &mut LfmBuilder, bits: &[Bit]) -> Felt {
    kc_body::tr::bits_to_felt(b, bits)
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
    let (d, _) = kc_body::b3::absorb_all(b, stream, len_bytes, false);
    WrapDigest::from_pair(d[0], d[1])
}

/// `Blake3Std` over `prefix ‖ rest`, where the `skip` 64-byte blocks of `prefix` are already
/// compressed into the chaining value `midstate` (a pure function of program constants), and
/// `stream` holds the halves of `rest` alone; `len_bytes` is the whole message's length. The
/// value-blind body's ([`kc_body::b3::resumed`]).
pub fn blake3_256_resumed(
    b: &mut LfmBuilder,
    midstate: &[u32; 8],
    skip: usize,
    stream: &[Felt],
    len_bytes: usize,
) -> Blake3Digest {
    let d = kc_body::b3::resumed(b, midstate, skip, stream, len_bytes);
    WrapDigest::from_pair(d[0], d[1])
}

/// [`blake3_256_resumed`] over FELTS rather than their halves: each value its canonical eight
/// big-endian bytes, entering as `Felts` blocks ([`kc_body::b3::felts_resumed`]).
pub fn blake3_felts_resumed(
    b: &mut LfmBuilder,
    midstate: &[u32; 8],
    skip: usize,
    values: &[Felt],
) -> Blake3Digest {
    let d = kc_body::b3::felts_resumed(b, midstate, skip, values);
    WrapDigest::from_pair(d[0], d[1])
}

/// [`blake3_256`] returning BOTH digests, plain and byte-reversed, off the one compression that
/// produces them.
pub fn blake3_256_with_rev(
    b: &mut LfmBuilder,
    stream: &[Felt],
    len_bytes: usize,
) -> (Blake3Digest, [Cell; 2]) {
    let (d, rev) = kc_body::b3::absorb_all(b, stream, len_bytes, true);
    (WrapDigest::from_pair(d[0], d[1]), rev.expect("requested"))
}

// ============================== BLAKE2b (lean B2L) ==============================

/// The build's BLAKE2b output length: the base proof's node width.
pub const B2_OUTLEN: u8 = multilinear::whir_hash::WHIR_DIGEST_BYTES as u8;

/// A BLAKE2b output's digest as the machine carries a node: its first two words (32 bytes), and
/// under a 40-byte output the tail word `(h'8, h'9, 0, 0)` the head writes as the third.
pub fn b2_digest(o: &super::builder::B2Out) -> WrapDigest {
    if B2_OUTLEN == 40 {
        let tail = o
            .tail
            .expect("a 40-byte output's last block writes its tail word");
        return WrapDigest::from_cells(&[o.words[0], o.words[1], tail]);
    }
    WrapDigest::from_pair(o.words[0], o.words[1])
}

/// The transcript's 32-byte squeeze of a BLAKE2b output: its first two words, whatever the
/// output length (`Blake2b320Sponge` squeezes the first 32 of its 40 bytes).
pub fn b2_digest32(o: &super::builder::B2Out) -> WrapDigest {
    WrapDigest::from_pair(o.words[0], o.words[1])
}
//
// PoC (160-bit plan, piece 3): the in-circuit BLAKE2b constructions on `Instr::B2l`, the
// recursion's side of the base proof's `blake2b-256` / `blake2b-320` hashes. Each is RFC 7693
// unkeyed sequential BLAKE2b over the same bytes its BLAKE3 twin hashes: 128-byte blocks, zero
// padding, the byte counter and final flag program constants. The output length is the caller's
// (32 or 40); a digest is `h'`'s first words.

/// The lean BLAKE2b chain over `halves` (two 64-byte halves a block) of a `len_bytes`-byte
/// message, from the parameter-block IV. The last block also writes its tail word under a
/// 40-byte output and, when `want_rev`, the reversed first 32 digest bytes.
pub fn blake2b_chain(
    b: &mut LfmBuilder,
    outlen: u8,
    halves: &[[super::builder::B2Half; 2]],
    len_bytes: usize,
    want_rev: bool,
) -> super::builder::B2Out {
    use super::builder::B2Cv;
    assert_eq!(
        halves.len(),
        len_bytes.div_ceil(super::blake2b_lean::BLOCK_BYTES).max(1),
        "one block a 128 bytes of the message, at least one"
    );
    let mut cv = B2Cv::Iv;
    let mut out = None;
    for (i, block) in halves.iter().enumerate() {
        let last = i + 1 == halves.len();
        let t = len_bytes.min(super::blake2b_lean::BLOCK_BYTES * (i + 1)) as u64;
        let o = b.b2_compress(
            outlen,
            cv,
            *block,
            t,
            last,
            last && outlen == 40,
            last && want_rev,
        );
        cv = B2Cv::Words(o.words);
        out = Some(o);
    }
    out.expect("a chain compresses at least one block")
}

/// BLAKE2b of `values`' canonical big-endian bytes, optionally after a 64-byte prefix of four
/// lane words (a joint leaf's): every value half a `Felts` half, eight felts each, zero felts
/// past the values (zero bytes, BLAKE2b's padding).
pub fn blake2b_felts(
    b: &mut LfmBuilder,
    outlen: u8,
    prefix: Option<[Cell; 4]>,
    values: &[Felt],
) -> super::builder::B2Out {
    use super::builder::B2Half;
    let zero = b.felt_const(FE::zero());
    let skip = usize::from(prefix.is_some());
    let len_bytes = 64 * skip + 8 * values.len();
    let n_halves = 2 * len_bytes.div_ceil(super::blake2b_lean::BLOCK_BYTES).max(1);
    let mut hs: Vec<B2Half> = Vec::with_capacity(n_halves);
    if let Some(p) = prefix {
        hs.push(B2Half::Lanes(p));
    }
    let mut at = 0usize;
    while hs.len() < n_halves {
        let felt = |k: usize| values.get(at + k).copied().unwrap_or(zero);
        let w0 = b.pack_word([felt(0), felt(1), felt(2), felt(3)]);
        let w1 = b.pack_word([felt(4), felt(5), felt(6), felt(7)]);
        hs.push(B2Half::Felts([w0, w1]));
        at += 8;
    }
    let blocks: Vec<[B2Half; 2]> = hs.chunks(2).map(|c| [c[0], c[1]]).collect();
    blake2b_chain(b, outlen, &blocks, len_bytes, false)
}

/// BLAKE2b of a byte stream supplied as `u32`-half felts (four bytes each, little-endian, as
/// [`blake3_256`] takes it): 32 halves a block as eight lane words, the zero cell past the end.
///
/// The digest is of the first `len_bytes` bytes alone: a final partial half is replaced by its
/// low `len_bytes mod 4` bytes (one `BitDec` and `8·r − 1` `MulAdd`s), so its unused high bytes
/// cannot enter the block whatever the caller left there.
pub fn blake2b_bytes(
    b: &mut LfmBuilder,
    outlen: u8,
    stream: &[Felt],
    len_bytes: usize,
    want_rev: bool,
) -> super::builder::B2Out {
    use super::builder::B2Half;
    use super::keccak_host::num_stream_halves;
    assert_eq!(
        stream.len(),
        num_stream_halves(len_bytes),
        "ceil(len / 4) halves"
    );
    let zero = b.felt_const(FE::zero());
    let mut stream = stream.to_vec();
    let r = len_bytes % 4;
    if r != 0 {
        // `BitDec` decomposes the canonical value; the low `8·r` bits recomposed are the
        // declared bytes, below `2^(8·r)`.
        let last = stream.last_mut().expect("a partial half is a half");
        let bits = b.bit_dec(*last, 8 * r);
        *last = bits_to_felt(b, &bits);
    }
    let blocks = len_bytes.div_ceil(super::blake2b_lean::BLOCK_BYTES).max(1);
    // Design B (160 ROM): block by block, each block's eight packs then its compression under one
    // census scope, so a long absorb is a run of one body. The byte count is a fresh constant row
    // read in the data-counter mode (a value slot, not an immediate that differs per position and
    // per length), in every program: the level-1 (uniform literals) and the legs alike, so that
    // body depends neither on the block's position nor on the absorb's length.
    let mut cv = super::builder::B2Cv::Iv;
    let mut out = None;
    for block in 0..blocks {
        let _s = super::builder::census_hook::Scope::new("b2_block");
        let mut word = |w: usize| {
            let lane = |l: usize| {
                let g = 32 * block + 4 * w + l;
                if g < stream.len() { stream[g] } else { zero }
            };
            b.pack_word([lane(0), lane(1), lane(2), lane(3)])
        };
        let ws: [Cell; 8] = core::array::from_fn(&mut word);
        let halves = [
            B2Half::Lanes([ws[0], ws[1], ws[2], ws[3]]),
            B2Half::Lanes([ws[4], ws[5], ws[6], ws[7]]),
        ];
        let last = block + 1 == blocks;
        let t = len_bytes.min(super::blake2b_lean::BLOCK_BYTES * (block + 1)) as u64;
        let count = super::builder::B2Count::Word {
            base: b.felt_fresh(FE::from(t)).as_cell(),
            delta: 0,
        };
        let o = b.b2_compress_at(
            outlen,
            cv,
            halves,
            count,
            last,
            last && outlen == 40,
            last && want_rev,
        );
        cv = super::builder::B2Cv::Words(o.words);
        out = Some(o);
    }
    out.expect("a chain compresses at least one block")
}

/// The BLAKE2b-256 Merkle parent: one compression over `left ‖ right` (two words each, 64
/// bytes), the block's second half zero.
pub fn blake2b_pair(b: &mut LfmBuilder, left: &[Cell], right: &[Cell]) -> WrapDigest {
    use super::builder::{B2Cv, B2Half};
    if left.len() == 3 && right.len() == 3 {
        return blake2b_pair40(b, left, right);
    }
    assert!(
        left.len() == 2 && right.len() == 2,
        "a 32-byte node is two words"
    );
    let zero = b.digest_const([FE::zero(); 4]).as_cell();
    let o = b.b2_compress(
        32,
        B2Cv::Iv,
        [
            B2Half::Lanes([left[0], left[1], right[0], right[1]]),
            B2Half::Lanes([zero; 4]),
        ],
        64,
        true,
        false,
        false,
    );
    WrapDigest::from_pair(o.words[0], o.words[1])
}

/// The BLAKE2b-320 Merkle parent: one compression over `left ‖ right`, 80 bytes (each node's ten
/// halves: two words and its tail word's first two lanes), the block's last 48 bytes zero.
///
/// The node words do not align with the block's 4-lane words past byte 32, so the tails and the
/// right node are re-packed: `Unpack` of the left tail and the right node's three words, three
/// `Pack`s. A tail's two padding lanes are never read, so the 40 bytes alone decide the parent.
/// (A head "two nodes" block mode reading the six node words straight onto block lanes would save
/// those seven rows; not built.)
pub fn blake2b_pair40(b: &mut LfmBuilder, left: &[Cell], right: &[Cell]) -> WrapDigest {
    use super::builder::{B2Cv, B2Half};
    assert!(
        left.len() == 3 && right.len() == 3,
        "a 40-byte node is three words"
    );
    let lt = b.unpack(left[2]);
    let r0 = b.unpack(right[0]);
    let r1 = b.unpack(right[1]);
    let rt = b.unpack(right[2]);
    let w2 = b.pack_word([lt[0], lt[1], r0[0], r0[1]]);
    let w3 = b.pack_word([r0[2], r0[3], r1[0], r1[1]]);
    let w4 = b.pack_word([r1[2], r1[3], rt[0], rt[1]]);
    let zero = b.digest_const([FE::zero(); 4]).as_cell();
    let o = b.b2_compress(
        40,
        B2Cv::Iv,
        [
            B2Half::Lanes([left[0], left[1], w2, w3]),
            B2Half::Lanes([w4, zero, zero, zero]),
        ],
        80,
        true,
        true,
        false,
    );
    b2_digest(&o)
}

/// The pre-port BLAKE3 core and `pow_bits`, kept as the stage-2 test oracle.
#[cfg(test)]
mod legacy_b3 {
    #![allow(dead_code)]
    use super::super::builder::{Bit, Cell, Felt, LfmBuilder};
    use super::{Blake3Digest, WrapDigest};
    use crate::tables::types::FE;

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
        use super::super::blake3::chain::BLOCK_LEN;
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
    /// prefix's `skip` blocks already the chaining value `midstate`. The values
    /// enter as `Felts` blocks (no `BitDec` a value).
    pub fn blake3_felts_resumed(
        b: &mut LfmBuilder,
        midstate: &[u32; 8],
        skip: usize,
        values: &[Felt],
    ) -> Blake3Digest {
        use super::super::blake3::chain::BLOCK_LEN;
        let _ = b.felt_const(FE::zero());
        let h = midstate_words(b, midstate);
        b3_felt_chain(
            b,
            ChainStart::Words(h),
            skip,
            values,
            skip * BLOCK_LEN + 8 * values.len(),
        )
    }

    /// Where a BLAKE3 chain starts: BLAKE3's IV (the lean head reads none), or a
    /// chaining value held in two words (a digest, or a prefix's midstate).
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
        block: super::super::builder::B3Block,
        block_len: u32,
        flags: u32,
        want_rev: bool,
    ) -> ([Cell; 2], Option<[Cell; 2]>) {
        use super::super::builder::B3Cv;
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
        use super::super::blake3::chain::{BLOCK_LEN, block_flags, block_len_of, num_blocks};
        use super::super::builder::B3Block;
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
        // The zero cell first: interning emits a `Const` at first use, so this
        // order is the program's (the chain's own lookup below is a hit). The lean
        // IV row reads no chaining value: nothing to intern.
        let _ = b.felt_const(FE::zero());
        blake3_chain_from(b, ChainStart::Iv, 0, stream, len_bytes, want_rev)
    }

    /// The chain of [`blake3_absorb_all`] from chaining value `h` at block
    /// `first`: blocks `first..` of a `len_bytes`-byte message whose halves from
    /// byte `64 · first` on are `stream`. At `first = 0` from the IV it is the
    /// whole message's chain, row for row.
    fn blake3_chain_from(
        b: &mut LfmBuilder,
        start: ChainStart,
        first: usize,
        stream: &[Felt],
        len_bytes: usize,
        want_rev: bool,
    ) -> (Blake3Digest, Option<[Cell; 2]>) {
        use super::super::blake3::chain::{BLOCK_LEN, block_flags, block_len_of, num_blocks};
        use super::super::keccak_host::{BYTES_PER_HALF, num_stream_halves};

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
        let mut cv = start;

        for block in first..blocks {
            // Design B: one compression is one body, whatever the message length.
            let _s = super::super::builder::census_hook::Scope::new("wrap_block");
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
            // The lean tables' row: `block_len` and the flags are the row's
            // constants, the chaining value the IV or the last digest.
            let (out, rev_words) = b3_lean_compress(
                b,
                cv,
                super::super::builder::B3Block::Lanes(message),
                block_len_of(block, len_bytes),
                block_flags(block, blocks),
                last && want_rev,
            );
            if rev_words.is_some() {
                rev = rev_words;
            }
            cv = ChainStart::Words(out);
        }

        match cv {
            ChainStart::Words([d0, d1]) => (WrapDigest::from_pair(d0, d1), rev),
            ChainStart::Iv => unreachable!("a chain compresses at least one block"),
        }
    }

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
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;

    /// The ported BLAKE3 core and `pow_bits` are the pre-port ones instruction for instruction
    /// and scope mark for scope mark, over message lengths across block edges, resumed chains,
    /// felt chains and the reversed digest; and the body crate's chain schedule is the host's.
    #[test]
    fn ported_b3_core_matches_the_legacy_one() {
        use super::super::blake3::chain;
        use super::super::builder::census_hook;
        for len in 0..1100usize {
            assert_eq!(
                kc_body::b3::num_blocks(len),
                chain::num_blocks(len),
                "{len}"
            );
            for i in 0..chain::num_blocks(len) {
                assert_eq!(
                    kc_body::b3::block_len_of(i, len),
                    chain::block_len_of(i, len)
                );
                assert_eq!(
                    kc_body::b3::block_flags(i, chain::num_blocks(len)),
                    chain::block_flags(i, chain::num_blocks(len))
                );
            }
        }
        let mid: [u32; 8] = core::array::from_fn(|i| 0x0101_0101 * (i as u32 + 1));
        let run = |legacy: bool| {
            census_hook::ON.with(|o| o.set(true));
            census_hook::N.with(|n| n.set(0));
            census_hook::MARKS.with(|m| m.borrow_mut().clear());
            let mut b = LfmBuilder::new().with_uniform_literals(true);
            let halves: Vec<Felt> = (0..80u64)
                .map(|i| b.felt_lit(FE::from(i * 7 + 1)))
                .collect();
            for len in [0usize, 1, 4, 63, 64, 65, 128, 200, 300] {
                let h = &halves[..len.div_ceil(4)];
                let d = if legacy {
                    legacy_b3::blake3_256(&mut b, h, len)
                } else {
                    blake3_256(&mut b, h, len)
                };
                let (r, rv) = if legacy {
                    legacy_b3::blake3_256_with_rev(&mut b, h, len)
                } else {
                    blake3_256_with_rev(&mut b, h, len)
                };
                let _ = (d, r, rv);
            }
            for (skip, len) in [(1usize, 65usize), (1, 130), (2, 200)] {
                let h = &halves[..(len - 64 * skip).div_ceil(4)];
                let _ = if legacy {
                    legacy_b3::blake3_256_resumed(&mut b, &mid, skip, h, len)
                } else {
                    blake3_256_resumed(&mut b, &mid, skip, h, len)
                };
            }
            for (skip, n) in [(1usize, 1usize), (1, 9), (2, 16)] {
                let _ = if legacy {
                    legacy_b3::blake3_felts_resumed(&mut b, &mid, skip, &halves[..n])
                } else {
                    blake3_felts_resumed(&mut b, &mid, skip, &halves[..n])
                };
            }
            let bits: Vec<Bit> = (0..4).map(|i| b.bit_dec(halves[i], 1)[0]).collect();
            let fs: Vec<FE> = (0..4u64).map(|i| FE::from(3 + i)).collect();
            for scale in [FE::one(), FE::from(5u64)] {
                let _ = if legacy {
                    legacy_b3::pow_bits(&mut b, &bits, &fs, scale)
                } else {
                    pow_bits(&mut b, &bits, &fs, scale)
                };
            }
            census_hook::ON.with(|o| o.set(false));
            let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
            format!("{:?} {:?}", b.instrs(), marks)
        };
        assert_eq!(run(true), run(false));
    }
}
