//! The Fiat–Shamir transcript for an ALGEBRAIC commitment hash — the host side
//! of the seam whose other side is [`super::edsl::SpongeVar`].
//!
//! # The problem this module exists to solve (item A2)
//!
//! A wrap program verifies a proof the HOST produced, which means the in-VM
//! transcript replay must re-derive exactly the challenges the host derived. Get
//! that wrong and Fiat–Shamir does not fail loudly — the walk reconstructs
//! nothing, some difference that should have been non-zero is inverted, and the
//! executor reports `DivByZero` at an address that names neither the hash nor
//! the site (the diagnostic signature `edsl::WrapHash::production`'s header
//! warns about).
//!
//! Under the byte hashes the two sides agree because both are byte sponges. An
//! algebraic hash absorbs FIELD ELEMENTS, while `IsTranscript` — the trait the
//! STARK prover and verifier are generic over — offers `append_bytes`. **The
//! encoding between those two is the convention this module pins.**
//!
//! # ✓ What made this tractable
//!
//! Three facts, each verified rather than assumed:
//!
//! 1. **The transcript is a caller-supplied parameter, not a fixed type.**
//!    `prove`/`verify` take `transcript: &mut impl IsStarkTranscript<..>`, so an
//!    algebraic transcript is a new type, not a modification of
//!    `DefaultTranscript`. Nothing the byte path uses is edited.
//! 2. **`IsTranscript` is already felt-native where it matters** —
//!    `append_field_element` and `sample_field_element` speak
//!    `FieldElement`, not bytes. Only `append_bytes` and `state()` are byte-typed.
//! 3. **`append_bytes` has a tiny, regular call surface.** Across the whole
//!    STARK core it is called with exactly two things: **32-byte Merkle roots**
//!    and **8-byte integers** (query indices, heights, widths, the grinding
//!    nonce). A 32-byte root under an algebraic hash *is* four felts, and the
//!    in-VM `SpongeVar::absorb` consumes exactly one four-felt cell.
//!
//! # ★ THE CONVENTION
//!
//! The state is ONE cell, zero-initialised, and every step is one `LFM_HASH`
//! transcript-domain step — identical to [`super::edsl::SpongeVar`], because
//! matching it is the entire point.
//!
//! | operation | absorbs |
//! |---|---|
//! | `append_bytes(b)` | `[len(b), 0, 0, 0]` as a DIGEST cell, then `⌈len/32⌉` payload cells, each 32 bytes read as four canonical BIG-endian `u64` felts, the last zero-padded |
//! | `append_field_element(x)` | `x`'s three Fp3 coefficients as one DATA cell `[x0, x1, x2, 0]`, through the LEAF encoding |
//! | `state()` | the four state felts, canonical big-endian — the grinding seed |
//! | `sample_field_element()` | squeeze one cell, read lanes 0–2 as Fp3 |
//! | `sample_u64(n)` | squeeze one cell, lane 0 canonical, masked to `n − 1` |
//!
//! ## Why the length prefix — it is the injectivity argument
//!
//! ⚠ Without it the absorb is **not injective** and Fiat–Shamir is not binding:
//! a 32-byte root and an 8-byte integer would both become one cell, so a root
//! whose last 24 bytes are zero would be indistinguishable from the integer in
//! its first 8. Prefixing the byte length separates every call by construction,
//! at a cost of one extra cell per call — and `append_bytes` runs on the order
//! of 10² times per verify, so the cost is noise.
//!
//! The rule is deliberately UNIFORM rather than special-cased on 32 and 8. A
//! conditional encoding is how a collision gets introduced later by someone
//! adding a third call shape.
//!
//! ## ⚠ Byte order: ONE rule, and integers come in byte-swapped
//!
//! Felt↔byte is **canonical BIG-endian** everywhere on the algebraic path —
//! the transcript, the Merkle nodes and the leaf buffers — because that is
//! what `ByteConversion::write_bytes_be` already does for a Goldilocks felt
//! (`canonical_u64().to_be_bytes()`), and that is how every leaf the STARK
//! serialises reaches a commitment backend. A little-endian island here and a
//! big-endian one there is how a root gets produced that nobody can reproduce.
//!
//! The consequence, stated because it looks wrong at first glance: the STARK
//! core hands `append_bytes` **little-endian** integers
//! (`(idx as u64).to_le_bytes()`), so the resulting felt is the byte-SWAP of
//! that integer. This is harmless — those call sites carry compile-time
//! constants, so an emitter materialises whatever felt the rule produces and
//! no runtime swap exists anywhere — but it must be DERIVED from the rule at
//! both ends rather than assumed. The differential gate caught precisely this:
//! a machine side that hand-wrote `FE::from(idx)` disagreed with the host.
//!
//! ## Why DIGEST cells for bytes and a DATA cell for field elements
//!
//! It mirrors `SpongeVar` exactly: `absorb` is for digests, `absorb_felts` for
//! data, and the two are different hash domains. Roots and lengths are digests
//! and small integers — opaque, already committed. A field element is data that
//! an adversary chooses, so it enters through the LEAF encoding, the same way
//! data enters a Merkle tree. Using one domain for both would give a program
//! that absorbs a root the ability to claim it absorbed a field element.
//!
//! ## `sample_u64` is CONSTANT-CONSUMPTION, and it has to be
//!
//! ✓ VERIFIED every call site in the STARK core passes a power of two
//! (`domain_size >> 1`, `1 << (h_max − 1)`, `1 << 9`). The incumbent
//! `DefaultTranscript` rejection-samples, but at a power-of-two bound its
//! threshold is zero and the loop never rejects — which is why the in-VM replay
//! can encode one draw. This implementation masks, so it consumes exactly one
//! cell per draw unconditionally: a straight-line machine cannot emit a loop
//! whose trip count depends on a sampled value (`SOUNDNESS.md` §6.3).
//!
//! # What pins it
//!
//! [`tests::the_host_transcript_and_the_machine_replay_derive_the_same_challenges`]
//! is the gate: it emits a program that drives `SpongeVar` through the same
//! sequence, proves it, and compares the machine's published challenges against
//! this type's. A divergence fails there rather than inside a query walk.

use math::field::traits::IsPrimeField;

use crypto::fiat_shamir::is_transcript::{IsStarkTranscript, IsTranscript};

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::edsl::SQUEEZE_MARK;
use super::hash::{HasherKind, LfmHasher};
use super::word::LfmWord;

/// Bytes one cell carries: four Goldilocks felts, canonical little-endian.
pub const BYTES_PER_CELL: usize = 4 * 8;

/// The Fiat–Shamir transcript over an algebraic `LFM_HASH` tenant.
///
/// Parameterised by [`HasherKind`] rather than fixed, so RPO, RPX and the
/// Poseidon reference share one implementation and a new candidate costs
/// nothing here — the objective this whole lane is organised around.
#[derive(Clone, Debug)]
pub struct AlgebraicTranscript {
    state: LfmWord,
    squeeze_index: u32,
    hasher: HasherKind,
}

impl AlgebraicTranscript {
    /// A fresh transcript under `hasher`, state zero.
    pub fn new(hasher: HasherKind) -> Self {
        Self {
            state: [FE::zero(); 4],
            squeeze_index: 0,
            hasher,
        }
    }

    /// A fresh transcript under `hasher` with `seed` absorbed — the counterpart
    /// of `DefaultTranscript::new(seed)`.
    ///
    /// ★ **The seed is the transcript's FIRST `append_bytes` call and nothing
    /// more special than that.** That is what lets the machine's
    /// `TranscriptReplay::new` mirror it with a single `append_const_bytes`, and
    /// saying it as a constructor rather than leaving every caller to remember
    /// the first absorb is what stops the two sides disagreeing about whether
    /// the seed is INSIDE the transcript or beside it. The byte transcript makes
    /// that choice in its constructor; so does this.
    pub fn with_seed(hasher: HasherKind, seed: &[u8]) -> Self {
        let mut t = Self::new(hasher);
        t.append_bytes(seed);
        t
    }

    /// `SQ(i) = [SQUEEZE_MARK, i, 0, 0]` — the advance operand, identical to
    /// `SpongeVar`'s.
    pub fn squeeze_operand(i: u32) -> LfmWord {
        [
            FE::from(u64::from(SQUEEZE_MARK)),
            FE::from(u64::from(i)),
            FE::zero(),
            FE::zero(),
        ]
    }

    /// The state as it stands — what the KATs pin and what `state()` serialises.
    pub fn state_word(&self) -> LfmWord {
        self.state
    }

    /// One transcript step against a DIGEST cell.
    pub fn absorb_cell(&mut self, c: &LfmWord) {
        self.state = self.hasher.transcript(&self.state, c);
    }

    /// Absorb a cell of four arbitrary FIELD ELEMENTS, through the leaf
    /// encoding — the DATA domain.
    pub fn absorb_felts(&mut self, c: &LfmWord) {
        let d = self.hasher.leaf(&[FE::zero(); 4], c);
        self.absorb_cell(&d);
    }

    /// Output the current state, then advance past it with `SQ(i)`.
    ///
    /// Output-then-advance, so no squeezed value is ever the state a later step
    /// absorbs into — the ordering `SpongeVar::squeeze_cell` documents.
    pub fn squeeze_cell(&mut self) -> LfmWord {
        let out = self.state;
        let sq = Self::squeeze_operand(self.squeeze_index);
        self.state = self.hasher.transcript(&self.state, &sq);
        self.squeeze_index += 1;
        out
    }

    /// ★ **THE `append_bytes` RULE, stated once.** The cells that call absorbs,
    /// in order: the length, then the payload in 32-byte groups.
    ///
    /// ⚠ **Exported so the MACHINE side derives from it rather than restating
    /// it.** Every constant an emitter needs for a byte absorb comes from here.
    /// This is the third time this lane has written a host↔machine encoding,
    /// and twice the differential caught a machine side that had hand-written a
    /// constant which agreed with the rule until the rule moved. A restated
    /// convention is a convention with two definitions, and the second one is
    /// always the one that rots.
    pub fn append_bytes_cells(bytes: &[u8]) -> Vec<LfmWord> {
        let mut cells = Vec::with_capacity(1 + bytes.len().div_ceil(BYTES_PER_CELL));
        cells.push([
            FE::from(bytes.len() as u64),
            FE::zero(),
            FE::zero(),
            FE::zero(),
        ]);
        cells.extend(bytes.chunks(BYTES_PER_CELL).map(Self::bytes_to_cell));
        cells
    }

    /// ★ **THE `append_field_element` RULE, stated once** — an Fp3 element as
    /// one DATA cell. Exported for the same reason as
    /// [`Self::append_bytes_cells`].
    pub fn field_element_cell(element: &FEE) -> LfmWord {
        let v = element.value();
        [v[0], v[1], v[2], FE::zero()]
    }

    /// Read 32 bytes as four canonical BIG-endian felts. The inverse of
    /// [`Self::cell_to_bytes`].
    ///
    /// ★ **Big-endian, and that is not arbitrary.** It is the convention
    /// `ByteConversion::write_bytes_be` already uses for a Goldilocks felt
    /// (`canonical_u64().to_be_bytes()`), which is how every leaf the STARK
    /// serialises reaches a commitment backend. One rule for felt↔byte across
    /// the whole algebraic path — the transcript, the Merkle nodes and the leaf
    /// buffers — rather than a little-endian island here and a big-endian one
    /// there, which is the kind of asymmetry that produces a root nobody can
    /// reproduce.
    ///
    /// ⚠ Bytes reaching here are Merkle roots produced by an algebraic backend,
    /// i.e. already canonical felts. A non-canonical eight-byte group would
    /// reduce, and reduction is what would make two different roots absorb
    /// identically — so the backend's serialisation being canonical is a
    /// PRECONDITION of this convention, not a detail.
    pub fn bytes_to_cell(chunk: &[u8]) -> LfmWord {
        core::array::from_fn(|i| {
            let mut b = [0u8; 8];
            let start = i * 8;
            if start < chunk.len() {
                let end = (start + 8).min(chunk.len());
                b[..end - start].copy_from_slice(&chunk[start..end]);
            }
            FE::from(u64::from_be_bytes(b))
        })
    }

    /// Four felts as 32 canonical big-endian bytes — the inverse of
    /// [`Self::bytes_to_cell`], and the same rule `write_bytes_be` uses.
    pub fn cell_to_bytes(c: &LfmWord) -> [u8; BYTES_PER_CELL] {
        let mut out = [0u8; BYTES_PER_CELL];
        for (i, f) in c.iter().enumerate() {
            let v = GoldilocksField::canonical(f.value());
            out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

impl IsTranscript<GoldilocksExtension> for AlgebraicTranscript {
    /// An Fp3 element as one DATA cell `[x0, x1, x2, 0]`.
    fn append_field_element(&mut self, element: &FEE) {
        self.absorb_felts(&Self::field_element_cell(element));
    }

    /// The length prefix, then the payload in 32-byte cells. See the module
    /// header for why the prefix is the injectivity argument.
    fn append_bytes(&mut self, new_bytes: &[u8]) {
        for cell in Self::append_bytes_cells(new_bytes) {
            self.absorb_cell(&cell);
        }
    }

    /// The four state felts, canonical big-endian — the grinding seed.
    fn state(&self) -> [u8; 32] {
        Self::cell_to_bytes(&self.state)
    }

    fn sample_field_element(&mut self) -> FEE {
        let c = self.squeeze_cell();
        FEE::new([c[0], c[1], c[2]])
    }

    /// ⚠ Constant-consumption: exactly one cell, always. See the module header.
    fn sample_u64(&mut self, upper_bound: u64) -> u64 {
        debug_assert!(upper_bound > 0, "upper_bound must be greater than 0");
        debug_assert!(
            upper_bound.is_power_of_two(),
            "sample_u64 is masked, so a non-power-of-two bound ({upper_bound}) would be \
             biased; every STARK call site passes a power of two"
        );
        let c = self.squeeze_cell();
        GoldilocksField::canonical(c[0].value()) & (upper_bound - 1)
    }
}

impl IsStarkTranscript<GoldilocksExtension, GoldilocksField> for AlgebraicTranscript {}
