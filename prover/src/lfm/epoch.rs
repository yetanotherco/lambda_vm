//! Replay the per-table verifier transcript. Fork the shared Phase A state, absorb the table
//! separator when there is more than one table, then absorb the aux root and `L`. Draw `β` before
//! the composition root and `z` before both column-major OOD blocks and the claimed parts.
//!
//! After `γ`, interleave the FRI challenges and roots in verifier order, then absorb terminal
//! coefficients and handle grinding before drawing query indices. A root omitted from the
//! transcript leaves queries independent of its codeword. See [`emit_table_challenges`] for the
//! one-row input tree's position.
//!
//! Share the absorbed cells with the LogUp, quotient, DEEP and opening checks. Hinted copies would
//! let the prover check a value different from the one that fixed the challenges. [`emit_z_ood`]
//! draws once and enforces both domain exclusions, so a draw the host would reject cannot produce a
//! proof.

use crate::tables::types::{FE, FEE, GoldilocksExtension};

use super::builder::{Bit, Ext, Felt, LfmBuilder};
use super::fri::FriShape;
use super::layout::keccak::DIGEST_WORDS;
use super::transcript_replay::{ByteString, TranscriptReplay};

/// A sub-proof's AIR as the shape derivations read it: the block's VM AIRs and
/// the LFM chips alike.
pub type DynVmAir<'a> = dyn stark::traits::AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = GoldilocksExtension,
        PublicInputs = (),
    > + 'a;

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

/// The shape of one sub-proof's challenge replay. Every field is a program
/// constant: shape, never proof data.
#[derive(Clone, Debug)]
pub struct TableChallengeShape {
    /// Position in the epoch's table list — the fork's domain separator.
    pub index: usize,
    /// How many sub-proofs the epoch has. Production skips the separator
    /// entirely at one table (`verifier.rs:1264`), so this changes the bytes.
    pub num_tables: usize,
    /// Whether the sub-proof carries an aux (LogUp) trace root.
    pub has_aux_root: bool,
    /// Whether the sub-proof carries a bus contribution `L`.
    pub has_contribution: bool,
    /// `log2` of the trace length.
    pub log2_trace_length: u32,
    /// `log2` of the blowup factor.
    pub log2_blowup: u32,
    /// `ProofOptions::coset_offset`.
    pub coset_offset: FE,
    /// `(width, height)` of the current-row OOD block, as the proof carries it.
    pub ood_current_dims: (usize, usize),
    /// `(width, height)` of the pruned next-row OOD block.
    pub ood_next_dims: (usize, usize),
    /// Composition-poly parts — `air.composition_poly_degree_bound / N`.
    pub num_parts: usize,
    /// The FRI shape, which fixes how many `ζ`s are drawn and in what order the
    /// layer roots are absorbed.
    pub fri: FriShape,
    /// `ProofOptions::grinding_factor`. Zero means no nonce at all.
    pub grinding_factor: u8,
    /// `ProofOptions::fri_number_of_queries`.
    pub num_queries: usize,
}

impl TableChallengeShape {
    /// Derive the replay shape from the AIR, proof options and a power-of-two trace length. The
    /// verifier checks part count against the AIR degree bound, OOD blocks against their shape and
    /// `L` against `has_trace_interaction`.
    pub fn derive(
        air: &DynVmAir<'_>,
        index: usize,
        num_tables: usize,
        trace_length: usize,
    ) -> Self {
        use stark::verifier::IsStarkVerifier;
        debug_assert!(trace_length.is_power_of_two(), "a power-of-two trace");
        let opts = air.options();
        let log2_trace_length = trace_length.trailing_zeros();
        let log2_blowup = (opts.blowup_factor as usize).trailing_zeros();
        let layout = stark::verifier::Verifier::<
            crate::tables::types::GoldilocksField,
            GoldilocksExtension,
            (),
        >::ood_layout(air);
        Self {
            index,
            num_tables,
            has_aux_root: air.has_aux_trace(),
            has_contribution: air.has_trace_interaction(),
            log2_trace_length,
            log2_blowup,
            coset_offset: FE::from(opts.coset_offset),
            ood_current_dims: (
                air.trace_layout().0 + air.num_auxiliary_rap_columns(),
                layout.step_size(),
            ),
            ood_next_dims: (layout.expected_next_width(), layout.expected_next_height()),
            num_parts: air.composition_poly_degree_bound(trace_length) / trace_length,
            fri: FriShape::for_layout(
                opts,
                log2_trace_length + log2_blowup,
                stark::leaf_layout::table_leaf_layout(air, trace_length),
            ),
            grinding_factor: opts.grinding_factor,
            num_queries: opts.fri_number_of_queries,
        }
    }

    /// `log2` of the LDE domain.
    pub fn log2_lde_length(&self) -> u32 {
        self.log2_trace_length + self.log2_blowup
    }

    /// Use [`FriShape::index_bits`] so the sample bound matches the Merkle walk. Row-pair leaves
    /// halve the bound and one-row leaves use the full domain.
    pub fn index_bits(&self) -> usize {
        self.fri.index_bits()
    }

    fn check(&self) {
        assert!(
            self.index < self.num_tables,
            "the table index must be in range"
        );
        assert_eq!(
            self.fri.log2_lde_length,
            self.log2_lde_length(),
            "the FRI shape and the trace shape must describe one domain"
        );
        assert_eq!(
            self.fri.num_queries, self.num_queries,
            "the query count is one shape, declared once"
        );
        assert!(self.num_parts > 0, "a composition polynomial has parts");
    }
}

/// Share these proof-carried cells with the constraint, DEEP, FRI and LogUp checks so they consume
/// the same values the transcript absorbed.
pub struct TableAbsorbs<'a> {
    /// The aux trace root, present exactly when the AIR has an aux trace.
    pub aux_root: Option<&'a RootCells>,
    /// The bus contribution `L`. The LogUp closure sums THIS cell.
    pub contribution: Option<Ext>,
    /// The composition polynomial's committed root.
    pub composition_root: &'a RootCells,
    /// The current-row OOD block, ROW-major as the proof carries it
    /// (`width · height` cells).
    pub ood_current: &'a [Ext],
    /// The pruned next-row OOD block, row-major.
    pub ood_next: &'a [Ext],
    /// The claimed composition parts at `z^P`.
    pub parts: &'a [Ext],
    /// The committed FRI layer roots, in fold order.
    pub fri_roots: &'a [RootCells],
    /// The terminal polynomial's coefficients, low-to-high.
    pub fri_coeffs: &'a [Ext],
    /// Present when grinding is enabled. The nonce is a felt, so a host nonce at or above `p` has
    /// no LFM witness.
    pub nonce: Option<Felt>,
}

/// One table's challenges, as the cells the verification legs consume.
pub struct TableChallenges {
    /// The constraint-coefficient base. Production expands `β⁰ .. β^{n−1}` and
    /// splits the run into transition then boundary coefficients.
    pub beta: Ext,
    /// The OOD point.
    pub z: Ext,
    /// The DEEP batching challenge.
    pub gamma: Ext,
    /// `ζ₀ .. ζ_C`, or empty when the codeword never folds.
    pub zetas: Vec<Ext>,
    /// Query bits in low-to-high order. Keep the sampled width through the Merkle walk so a hinted
    /// felt cannot alias the same index through its discarded high bits.
    pub iota_bits: Vec<Vec<Bit>>,
}

/// Fork the shared transcript. The prefix already emitted its rows, and the table index is a
/// program constant.
pub fn fork_table(shared: &TranscriptReplay, index: usize, num_tables: usize) -> TranscriptReplay {
    assert!(index < num_tables, "the table index must be in range");
    let mut fork = shared.clone();
    if num_tables > 1 {
        fork.append_const_bytes(&(index as u64).to_le_bytes());
    }
    fork
}

/// Draw `z` once and require it to lie outside the trace domain and LDE coset. The host would
/// redraw on a miss. Both exclusions use `z^N`, so they share the same squaring chain.
pub fn emit_z_ood(
    b: &mut LfmBuilder,
    t: &mut TranscriptReplay,
    shape: &TableChallengeShape,
) -> Ext {
    let z = t.sample_ext(b);
    assert_z_outside_domains(b, z, shape);
    z
}

/// Check both domain exclusions independently of sampling so tests can exercise points the host
/// would reject.
pub fn assert_z_outside_domains(b: &mut LfmBuilder, z: Ext, shape: &TableChallengeShape) {
    assert_z_outside_domains_raw(
        b,
        z,
        shape.log2_trace_length,
        shape.log2_blowup,
        shape.coset_offset,
    );
}

/// [`assert_z_outside_domains`] from the three domain parameters directly —
/// the batched spine draws per-table `z`s without a per-table
/// [`TableChallengeShape`] to hand over.
pub fn assert_z_outside_domains_raw(
    b: &mut LfmBuilder,
    z: Ext,
    log2_trace_length: u32,
    log2_blowup: u32,
    coset_offset: FE,
) {
    // z^N by repeated squaring; N = 2^log2_trace_length.
    let mut z_pow_trace = z;
    for _ in 0..log2_trace_length {
        z_pow_trace = b.emul(z_pow_trace, z_pow_trace);
    }
    let one = b.ext_const(&FEE::one());
    assert_ne_ext(b, z_pow_trace, one);

    // (z^N)^blowup against coset_offset^lde — the offset power is a program
    // constant because the domain is shape.
    let mut z_pow_lde = z_pow_trace;
    for _ in 0..log2_blowup {
        z_pow_lde = b.emul(z_pow_lde, z_pow_lde);
    }
    let offset_pow = coset_offset
        .pow(1u64 << (log2_trace_length + log2_blowup))
        .to_extension::<GoldilocksExtension>();
    let offset_pow = b.ext_const(&offset_pow);
    assert_ne_ext(b, z_pow_lde, offset_pow);
}

/// Constrain `a ≠ b` by exhibiting `(a − b)⁻¹`.
///
/// `Div` is constrained as `OUT · B = A`, which for `A = 1` has no witness at
/// `B = 0`: the program is unprovable exactly when the two are equal.
fn assert_ne_ext(b: &mut LfmBuilder, x: Ext, y: Ext) {
    let d = b.esub(x, y);
    let one = b.ext_const(&FEE::one());
    let _ = b.ediv(one, d);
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

// Lets rejection tests draw a folding challenge before the one-row input root and check transcript
// divergence.
#[cfg(test)]
thread_local! {
    pub(super) static ZETA_BEFORE_INPUT_ROOT: core::cell::Cell<bool> =
        const { core::cell::Cell::new(false) };
}

#[inline]
fn zeta_before_input_root() -> bool {
    #[cfg(test)]
    {
        ZETA_BEFORE_INPUT_ROOT.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Replay one table's rounds 2 to 4 against a FORKED transcript.
///
/// `t` must be the fork ([`fork_table`]), not the shared transcript. Returns
/// the challenges as cells; every absorbed value came from the caller.
pub fn emit_table_challenges(
    b: &mut LfmBuilder,
    t: &mut TranscriptReplay,
    shape: &TableChallengeShape,
    absorbs: &TableAbsorbs<'_>,
) -> TableChallenges {
    shape.check();
    assert_eq!(
        absorbs.aux_root.is_some(),
        shape.has_aux_root,
        "the aux root's presence is shape"
    );
    assert_eq!(
        absorbs.contribution.is_some(),
        shape.has_contribution,
        "the contribution's presence is shape"
    );
    assert_eq!(
        absorbs.ood_current.len(),
        shape.ood_current_dims.0 * shape.ood_current_dims.1,
        "the current-row OOD block must match its declared dimensions"
    );
    assert_eq!(
        absorbs.ood_next.len(),
        shape.ood_next_dims.0 * shape.ood_next_dims.1,
        "the next-row OOD block must match its declared dimensions"
    );
    assert_eq!(absorbs.parts.len(), shape.num_parts, "one cell per part");
    assert_eq!(
        absorbs.fri_roots.len(),
        shape.fri.num_committed(),
        "one root per committed FRI layer"
    );
    assert_eq!(
        absorbs.fri_coeffs.len(),
        shape.fri.num_terminal_coeffs(),
        "the terminal polynomial's coefficient count is shape"
    );
    assert_eq!(
        absorbs.nonce.is_some(),
        shape.grinding_factor > 0,
        "a nonce exists exactly when grinding is on"
    );

    // ---- Phase C and the contribution bind, inside the fork.
    if let Some(root) = absorbs.aux_root {
        root.absorb(b, t);
    }
    if let Some(l) = absorbs.contribution {
        append_ext_cell(b, t, l);
    }

    // ---- Round 2: β, then the composition root.
    let beta = t.sample_ext(b);
    absorbs.composition_root.absorb(b, t);

    // ---- Round 3: z, then both OOD blocks COLUMN-major, then the parts.
    let z = emit_z_ood(b, t, shape);
    for (dims, block) in [
        (shape.ood_current_dims, absorbs.ood_current),
        (shape.ood_next_dims, absorbs.ood_next),
    ] {
        let (width, height) = dims;
        for col in 0..width {
            for row in 0..height {
                append_ext_cell(b, t, block[row * width + col]);
            }
        }
    }
    for part in absorbs.parts {
        append_ext_cell(b, t, *part);
    }

    // ---- Round 4: γ, the interleaved FRI commit phase, then the queries.
    let gamma = t.sample_ext(b);

    let mut zetas = Vec::with_capacity(shape.fri.num_zetas());
    for (j, root) in absorbs.fri_roots.iter().enumerate() {
        // Match the host FRI order. Draw each folding challenge before absorbing the resulting
        // layer root. For one-row leaves, absorb the DEEP input root before any folding challenge
        // so the prover cannot choose the input codeword after seeing the first challenge.
        if !(shape.fri.one_row() && j == 0) || zeta_before_input_root() {
            zetas.push(t.sample_ext(b));
        }
        root.absorb(b, t);
    }
    if shape.fri.total_folds() > 0 {
        zetas.push(t.sample_ext(b));
    }
    for c in absorbs.fri_coeffs {
        append_ext_cell(b, t, *c);
    }

    if let Some(nonce) = absorbs.nonce {
        let seed = t.state(b);
        emit_grinding_check(b, seed, nonce, shape.grinding_factor);
        // The byte transcript absorbs the nonce's big-endian halves. The algebraic transcript uses
        // the felt in lane 0.
        t.append_felt(b, nonce);
    }

    let iota_bits = (0..shape.num_queries)
        .map(|_| t.sample_u64_pow2(b, shape.index_bits()))
        .collect();

    TableChallenges {
        beta,
        z,
        gamma,
        zetas,
        iota_bits,
    }
}

/// Reconstruct the OOD grid from the same column-major cells the transcript absorbed. The
/// constraint and DEEP folds share that grid. Supply constant zero for pruned entries, as the
/// verifier does, so a prover cannot inject a value into a pruned slot.
pub fn emit_reconstruct_ood(
    b: &mut LfmBuilder,
    deep: &super::deep::DeepShape,
    current: &[Ext],
    next: &[Ext],
) -> Vec<Vec<Ext>> {
    let width = deep.num_total_cols;
    let mask_width = deep.next_row_cols.len();
    let next_rows = deep
        .num_eval_points
        .checked_sub(deep.step_size)
        .expect("the OOD grid is at least the current-row block");
    assert_eq!(
        current.len(),
        deep.step_size * width,
        "the current-row block is step_size × num_total_cols"
    );
    assert_eq!(
        next.len(),
        next_rows * mask_width,
        "the next-row block is (num_eval_points − step_size) × |next_row_cols|"
    );

    let zero = b.felt_const(FE::zero()).as_ext();
    let mut rows = Vec::with_capacity(deep.num_eval_points);
    for r in 0..deep.step_size {
        rows.push(current[r * width..(r + 1) * width].to_vec());
    }
    for r in 0..next_rows {
        let mut row = vec![zero; width];
        for (m, &col) in deep.next_row_cols.iter().enumerate() {
            assert!(
                col < width,
                "a next-row column must index into the trace: {col} against {width}"
            );
            row[col] = next[r * mask_width + m];
        }
        rows.push(row);
    }
    rows
}

/// Absorb an extension cell the way `append_field_element` streams it: three
/// coordinates, each eight big-endian bytes.
pub(super) fn append_ext_cell(b: &mut LfmBuilder, t: &mut TranscriptReplay, v: Ext) {
    let coords = b.unpack(v.as_cell());
    t.append_ext(b, [coords[0], coords[1], coords[2]]);
}

/// Match the host's `u32` register width. `BitDec` exposes the low 32 bits and recomposition forces
/// the whole felt to equal their sum. Keep this guard at assembly so a REGISTER root cannot bind a
/// register value the host cannot represent.
pub fn assert_u32(b: &mut LfmBuilder, v: Felt) {
    let bits = b.bit_dec(v, 32);
    let two = b.felt_const(FE::from(2u64));
    let mut acc = Felt(bits[31].addr());
    for k in (0..31).rev() {
        let bit = Felt(bits[k].addr());
        acc = b.mul_add(acc, two, bit);
    }
    b.assert_eq(v, acc);
}

/// Derive quotient coefficients from the sampled `β`. Hinted powers would let the prover choose
/// each transition or boundary coefficient.
pub fn emit_beta_powers(b: &mut LfmBuilder, beta: Ext, n: usize) -> Vec<Ext> {
    super::constraints::emit_alpha_powers(b, beta, n)
}

/// Derive COMMIT-bus bytes from the same halves the statement absorbed. Recompose each half from
/// its four `BitDec` bytes to enforce `u32`. Zero the unused high bytes of a partial half so the
/// absorbed bytes agree with the statement length.
pub fn emit_output_bytes(b: &mut LfmBuilder, halves: &[Felt], len_bytes: usize) -> Vec<Felt> {
    assert_eq!(
        halves.len(),
        len_bytes.div_ceil(4),
        "one half per four output bytes, the last one partial"
    );
    let mut out = Vec::with_capacity(len_bytes);
    let zero = b.felt_const(FE::zero());
    for (h, half) in halves.iter().enumerate() {
        let bits = b.bit_dec(*half, 32);
        let bytes: Vec<Felt> = (0..4)
            .map(|k| super::edsl::bits_to_felt(b, &bits[8 * k..8 * k + 8]))
            .collect();
        let mut acc = bytes[3];
        for k in (0..3).rev() {
            let shift = b.felt_const(FE::from(256u64));
            acc = b.mul_add(acc, shift, bytes[k]);
        }
        b.assert_eq(*half, acc);

        for (k, byte) in bytes.into_iter().enumerate() {
            if 4 * h + k < len_bytes {
                out.push(byte);
            } else {
                b.assert_eq(byte, zero);
            }
        }
    }
    out
}
