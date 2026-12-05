//! Registered programs are deterministic. Arena values can vary while compiled instructions, column
//! groups and program identities stay fixed. Every constructor that emits a hash names it:
//! `WrapHash::default()` is `Blake3`, but none relies on the default.

use crate::tables::types::{FE, FEE};

use super::builder::{Cell, LfmBuilder, LfmProgramSource};
use super::compiler::{LfmProgram, compile};
use super::edsl::WrapHash;

/// Exercise the machine's arithmetic, bit decomposition, selects, chained compression, hints and
/// public output. The registered program uses compression modes supported by BLAKE3.
pub fn trivial_program_source() -> LfmProgramSource {
    let mut b = LfmBuilder::new();

    let arena = b.declare_arena(4);
    let h: Vec<Cell> = (0..4).map(|i| b.hint_word(arena, i)).collect();

    // Base-field leg: s = 16, m = 112, q = m/s = 7; assert q == x.
    let x = b.felt_const(FE::from(7u64));
    let y = b.felt_const(FE::from(9u64));
    let s = b.add(x, y);
    let m = b.mul(s, x);
    let q = b.div(m, s);
    b.assert_eq(q, x);

    // Fp3 leg: product, Horner step, base scaling.
    let e1 = b.ext_const(&FEE::new([FE::from(1u64), FE::from(2u64), FE::from(3u64)]));
    let e2 = b.ext_const(&FEE::new([FE::from(4u64), FE::from(5u64), FE::from(6u64)]));
    let p = b.emul(e1, e2);
    let pm = b.emul_add(p, e1, e2);
    let _pb = b.emul_base(pm, q);

    // Bit-decomposition leg: m = 112 = 0b1110000; bits drive the selects.
    let bits = b.bit_dec(m, 8);
    let (l, _r) = b.select(bits[4], h[0], h[1]); // bit 4 of 112 = 1 → swap
    let (l2, _r2) = b.select(bits[0], l, h[2]); // bit 0 = 0 → pass through

    // Feed each digest back into the next compression to check that socket outputs are valid
    // inputs. This chain uses digest inputs; its BLAKE3 arena lanes must fit `u32`.
    let d0 = b.compress(h[0].as_digest(), h[1].as_digest());
    let d1 = b.compress(d0, l2.as_digest());
    let d2 = b.compress(d1, h[3].as_digest());

    // Public output: two chained digests and one ALU result.
    b.public(d1.as_cell());
    b.public(d2.as_cell());
    b.public(m.as_cell());

    b.finish()
}

pub fn trivial_program() -> LfmProgram {
    compile(trivial_program_source())
}

/// Keep this permutation fixture outside the registry. It exercises the three-cell contract under
/// Test and Poseidon; BLAKE3 pins `MODE_P` to zero.
#[cfg(test)]
pub fn permute_coverage_program_source() -> LfmProgramSource {
    let mut b = LfmBuilder::new();
    let arena = b.declare_arena(3);
    let h: Vec<Cell> = (0..3).map(|i| b.hint_word(arena, i)).collect();

    // Two permutations chained, so an output cell is also an input cell.
    let s0 = b.permute([h[0], h[1], h[2]]);
    let s1 = b.permute([s0[2], s0[0], s0[1]]);

    for c in s1 {
        b.public(c);
    }
    b.finish()
}

#[cfg(test)]
pub fn permute_coverage_program() -> LfmProgram {
    compile(permute_coverage_program_source())
}

/// Number of arena words the keccak-chain program ingests: one full state.
pub const KECCAK_CHAIN_ARENA_WORDS: u32 = super::layout::keccak::NUM_WORDS as u32;

/// Chain two Keccak permutations so the second reads the first's state words directly. This checks
/// both the `u32` lane layout and the two zero padding lanes.
pub fn keccak_chain_program_source() -> LfmProgramSource {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Keccak);

    let arena = b.declare_arena(KECCAK_CHAIN_ARENA_WORDS);
    let state: [Cell; 13] = core::array::from_fn(|i| b.hint_word(arena, i as u32));

    let once = b.keccak_f(state);
    let twice = b.keccak_f(once);

    // Expose enough to pin both permutations: the intermediate state's first
    // word and the final state's first two.
    b.public(once[0]);
    b.public(twice[0]);
    b.public(twice[1]);

    b.finish()
}

/// The registered 202-byte message crosses the rate boundary and shares its last `u32` half with
/// the first padding byte.
pub const KECCAK_SPONGE_LEN: usize = 202;

/// Publish Keccak over `len_bytes` hinted bytes. The byte length fixes the instruction count and
/// program identity.
pub fn keccak_sponge_program_source(len_bytes: usize) -> LfmProgramSource {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Keccak);
    let num_halves = super::keccak_host::num_stream_halves(len_bytes) as u32;
    let arena = b.declare_arena(num_halves);
    let stream: Vec<_> = (0..num_halves).map(|i| b.hint_felt(arena, i)).collect();
    let digest = super::edsl::keccak256(&mut b, &stream, len_bytes);
    b.public(digest[0]);
    b.public(digest[1]);
    b.finish()
}

pub fn keccak_sponge_program(len_bytes: usize) -> LfmProgram {
    compile(keccak_sponge_program_source(len_bytes))
}

/// Publish a BLAKE3 chain digest over `len_bytes` hinted bytes. This unregistered fixture pins the
/// builder to the BLAKE3 path.
pub fn blake3_sponge_program_source(len_bytes: usize) -> LfmProgramSource {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let num_halves = super::keccak_host::num_stream_halves(len_bytes) as u32;
    let arena = b.declare_arena(num_halves);
    let stream: Vec<_> = (0..num_halves).map(|i| b.hint_felt(arena, i)).collect();
    // The builder is pinned to BLAKE3 above, so this names the byte hash
    // directly — which a program that is ABOUT a hash should do anyway.
    let digest = super::edsl::wrap_hash_bytes(
        &mut b,
        super::edsl::ByteWrapHash::Blake3,
        &stream,
        len_bytes,
    );
    b.public(digest[0]);
    b.public(digest[1]);
    b.finish()
}

pub fn blake3_sponge_program(len_bytes: usize) -> LfmProgram {
    compile(blake3_sponge_program_source(len_bytes))
}

// ==================== R1d: the transcript replay ====================

/// Seed the registered transcript-replay program starts from — a program
/// constant, exactly as a domain separator would be. 24 bytes, so the segment
/// stays half-aligned for the machine-supplied absorbs that follow.
pub const TRANSCRIPT_SEED: &[u8] = b"lfm-transcript-replay-v0";

/// First absorb: 32 bytes, the shape a commitment root arrives in.
pub const TRANSCRIPT_ABSORB_A: usize = 32;

/// Second absorb: one full keccak rate, chosen so the segment it lands in
/// (32 reversed-digest bytes + 136) needs TWO rate blocks — the multi-block
/// path inside a replay, which no earlier test reaches.
pub const TRANSCRIPT_ABSORB_B: usize = 136;

/// Arena words the replay program ingests: both absorbs as `u32` halves.
pub const TRANSCRIPT_ARENA_HALVES: u32 =
    ((TRANSCRIPT_ABSORB_A + TRANSCRIPT_ABSORB_B) / super::keccak_host::BYTES_PER_HALF) as u32;

/// Index bits the replay program's `sample_u64` draw asks for.
pub const TRANSCRIPT_QUERY_BITS: usize = 20;

/// The R1d headline program: a scripted `DefaultTranscript` interleaving,
/// replayed in the machine, with every sampled value published.
///
/// The script is chosen so the emitter's bookkeeping is load-bearing at every
/// step. Buffer positions, in bytes, as the emitter tracks them:
///
/// | step                  | before | after | squeeze |
/// |-----------------------|--------|-------|---------|
/// | `append` A (32 B)     | 32     | 32    | —       |
/// | `sample_felt`         | 32     | 8     | **#1**  |
/// | `sample_felt`         | 8      | 16    | —       |
/// | `sample_ext` (3 draws)| 16     | 8     | **#2**  |
/// | `append` B (136 B)    | 8      | 32    | —       |
/// | `sample_u64_pow2`     | 32     | 8     | **#3**  |
/// | `sample_felt`         | 8      | 16    | —       |
/// | `sample()`            | 16     | 32    | **#4**  |
/// | `sample_felt`         | 32     | 8     | **#5**  |
///
/// So it exercises: a refill in the MIDDLE of an extension draw (squeeze #2
/// lands between coordinates 1 and 2), an absorb that invalidates a buffer with
/// 24 bytes still in it, a raw `sample()` that invalidates with 16 bytes still
/// in it, a two-block segment (squeeze #3), and both draw kinds. Get any of the
/// invalidation rules wrong and the values diverge from the real transcript.
/// ★ The hash the R1d replay is ABOUT, named once so a count over it cannot
/// drift from the program it counts.
///
/// `WrapHash::production` is deliberately NOT read here — its own doc carves out
/// the instruments that name their hash directly, and this is one of them. The
/// script is a BYTE sponge: the table above is denominated in 32- and 136-byte
/// segments and in which rate block each squeeze lands in, none of which is a
/// statement an algebraic sponge can be right or wrong about. Exporting it is
/// what lets `machine_tests::transcript_replay_cell_counts` count against the
/// same hash the builder used instead of against the pin, which read zero.
pub const TRANSCRIPT_REPLAY_WRAP_HASH: WrapHash = WrapHash::Blake3;

pub fn transcript_replay_program_source() -> LfmProgramSource {
    use super::builder::Felt;
    use super::edsl::bits_to_felt;
    use super::transcript_replay::TranscriptReplay;

    let halves_a = TRANSCRIPT_ABSORB_A / super::keccak_host::BYTES_PER_HALF;

    let mut b = LfmBuilder::new().with_wrap_hash(TRANSCRIPT_REPLAY_WRAP_HASH);
    let arena = b.declare_arena(TRANSCRIPT_ARENA_HALVES);
    let halves: Vec<Felt> = (0..TRANSCRIPT_ARENA_HALVES)
        .map(|i| b.hint_felt(arena, i))
        .collect();
    let (absorb_a, absorb_b) = halves.split_at(halves_a);

    let mut t = TranscriptReplay::new(TRANSCRIPT_SEED);
    t.append_halves(absorb_a);
    let f0 = t.sample_felt(&mut b);
    let f1 = t.sample_felt(&mut b);
    let e = t.sample_ext(&mut b);
    t.append_halves(absorb_b);
    let q = t.sample_u64_pow2(&mut b, TRANSCRIPT_QUERY_BITS);
    let qf = bits_to_felt(&mut b, &q);
    let f2 = t.sample_felt(&mut b);
    let s = t.sample(&mut b);
    let f3 = t.sample_felt(&mut b);

    b.public(f0.as_cell());
    b.public(f1.as_cell());
    b.public(e.as_cell());
    b.public(qf.as_cell());
    b.public(f2.as_cell());
    b.public(s[0]);
    b.public(s[1]);
    b.public(f3.as_cell());
    b.finish()
}

pub fn transcript_replay_program() -> LfmProgram {
    compile(transcript_replay_program_source())
}

/// Absorb a computed digest and sample a challenge to check the root lane ordering against the host
/// transcript.
pub fn transcript_absorb_digest_program_source(len_bytes: usize) -> LfmProgramSource {
    use super::builder::Felt;
    use super::transcript_replay::TranscriptReplay;

    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let num_halves = super::keccak_host::num_stream_halves(len_bytes) as u32;
    let arena = b.declare_arena(num_halves);
    let stream: Vec<Felt> = (0..num_halves).map(|i| b.hint_felt(arena, i)).collect();
    let digest = super::edsl::keccak256(&mut b, &stream, len_bytes);

    let mut t = TranscriptReplay::new(TRANSCRIPT_SEED);
    t.append_digest(&mut b, &digest);
    let f = t.sample_felt(&mut b);
    b.public(f.as_cell());
    b.finish()
}

pub fn transcript_absorb_digest_program(len_bytes: usize) -> LfmProgram {
    compile(transcript_absorb_digest_program_source(len_bytes))
}

// ============ R1e slice a: field elements on the wire (big-endian) ============

/// Absorb one field element in canonical big-endian order. Publish the raw squeeze so comparison
/// checks the exact stream.
pub fn append_felt_program_source() -> LfmProgramSource {
    use super::transcript_replay::TranscriptReplay;

    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(1);
    let v = b.hint_felt(arena, 0);
    let mut t = TranscriptReplay::new(TRANSCRIPT_SEED);
    t.append_felt(&mut b, v);
    let s = t.sample(&mut b);
    b.public(s[0]);
    b.public(s[1]);
    b.finish()
}

pub fn append_felt_program() -> LfmProgram {
    compile(append_felt_program_source())
}

/// The same for one CUBIC-EXTENSION element: coordinates 0, 1, 2, each 8 bytes
/// big-endian, 24 bytes total.
pub fn append_ext_program_source() -> LfmProgramSource {
    use super::builder::Felt;
    use super::transcript_replay::TranscriptReplay;

    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(3);
    let coords: [Felt; 3] = core::array::from_fn(|i| b.hint_felt(arena, i as u32));
    let mut t = TranscriptReplay::new(TRANSCRIPT_SEED);
    t.append_ext(&mut b, coords);
    let s = t.sample(&mut b);
    b.public(s[0]);
    b.public(s[1]);
    b.finish()
}

pub fn append_ext_program() -> LfmProgram {
    compile(append_ext_program_source())
}

// ==================== R1e slice b: the byte-level splice ====================

/// Deterministic constant bytes for the splice programs; the tests build the
/// host reference from the same function, so the two cannot drift apart.
pub fn splice_prefix(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
        .collect()
}

/// Deterministic machine-supplied bytes for the splice programs.
pub fn splice_dynamic(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(53).wrapping_add(29))
        .collect()
}

/// A constant prefix of `prefix_len` bytes followed by `num_halves` hinted
/// machine halves, then a raw squeeze. The shift under test is
/// `prefix_len % 4`; at 0 it takes the aligned fast path and serves as control.
pub fn splice_program_source(prefix_len: usize, num_halves: u32) -> LfmProgramSource {
    use super::builder::Felt;
    use super::transcript_replay::TranscriptReplay;

    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(num_halves);
    let halves: Vec<Felt> = (0..num_halves).map(|i| b.hint_felt(arena, i)).collect();
    let mut t = TranscriptReplay::new(&splice_prefix(prefix_len));
    t.append_halves_misaligned(&halves);
    let s = t.sample(&mut b);
    b.public(s[0]);
    b.public(s[1]);
    b.finish()
}

pub fn splice_program(prefix_len: usize, num_halves: u32) -> LfmProgram {
    compile(splice_program_source(prefix_len, num_halves))
}

/// Tag length of the alternating splice program — the real
/// `LAMBDAVM_CONTINUATION_EPOCH_V5` is exactly this long. (Every suffix this
/// tag has carried is 30 bytes, so the bump does not move this constant.)
pub const SPLICE_ALT_TAG: usize = 30;
pub const SPLICE_ALT_DIGEST_HALVES: u32 = 8;
pub const SPLICE_ALT_FIELD_HALVES: u32 = 2;

/// Exercise statement splicing where the 30-byte tag leaves a two-byte offset and a one-byte field
/// later changes it.
pub fn splice_alternating_program_source() -> LfmProgramSource {
    use super::builder::Felt;
    use super::transcript_replay::TranscriptReplay;

    let total = SPLICE_ALT_DIGEST_HALVES + 2 * SPLICE_ALT_FIELD_HALVES;
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(total);
    let h: Vec<Felt> = (0..total).map(|i| b.hint_felt(arena, i)).collect();
    let d = SPLICE_ALT_DIGEST_HALVES as usize;
    let f = SPLICE_ALT_FIELD_HALVES as usize;

    let mut t = TranscriptReplay::new(&splice_prefix(SPLICE_ALT_TAG));
    t.append_halves_misaligned(&h[..d]);
    t.append_const_bytes(&splice_prefix(8));
    t.append_halves_misaligned(&h[d..d + f]);
    t.append_const_bytes(&splice_prefix(1));
    t.append_halves_misaligned(&h[d + f..]);
    let s = t.sample(&mut b);
    b.public(s[0]);
    b.public(s[1]);
    b.finish()
}

pub fn splice_alternating_program() -> LfmProgram {
    compile(splice_alternating_program_source())
}

// ============ R1e slices c+d: the epoch statement and Phase A ============

/// Public-output length of the acceptance shape. Deliberately NOT a multiple of
/// four: an epoch's public output is collected one byte per COMMIT op, so the
/// unaligned case is the general one and the acceptance must exercise it.
pub const STMT_PUBLIC_OUTPUT_LEN: usize = 14;

/// Whether each of the acceptance shape's sub-proofs is preprocessed. Mixed on
/// purpose: the verifier absorbs a preprocessed commitment only for the airs
/// that have one, so a replay that absorbs unconditionally must diverge.
pub const STMT_PREPROCESSED: [bool; 3] = [true, false, true];

/// Halves per 32-byte commitment.
const ROOT_HALVES: u32 = 8;

/// Arena halves the statement-replay program reads.
pub fn stmt_arena_halves() -> u32 {
    let vars = ROOT_HALVES + STMT_PUBLIC_OUTPUT_LEN.div_ceil(4) as u32 + 2;
    let roots: u32 = STMT_PREPROCESSED
        .iter()
        .map(|&p| if p { 2 * ROOT_HALVES } else { ROOT_HALVES })
        .sum();
    vars + roots
}

/// Exercise the canonicity guard on hinted halves. The guard assumes `u32` halves, so this harness
/// alone does not range-check the hints.
pub fn canonicity_guard_program_source() -> LfmProgramSource {
    use super::transcript_replay::{Candidate, assert_canonical, candidate_to_felt};

    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(2);
    let c = Candidate {
        lo: b.hint_felt(arena, 0),
        hi: b.hint_felt(arena, 1),
    };
    assert_canonical(&mut b, c);
    let v = candidate_to_felt(&mut b, c);
    b.public(v.as_cell());
    b.finish()
}

pub fn canonicity_guard_program() -> LfmProgram {
    compile(canonicity_guard_program_source())
}

/// Verify the fixture's FRI opening with the transcript replay, Merkle openings, batching Horner,
/// two unnormalized folds and terminal check.
pub fn fri_toy_program_source() -> LfmProgramSource {
    use super::builder::Cell;
    use super::edsl::{self, SpongeVar};
    use super::fixture::{domain_constants, shape};

    let (omega, offset) = domain_constants();
    let omega_inv = omega.inv().expect("root of unity is invertible");
    let offset_inv = offset.inv().expect("coset offset is invertible");
    // Fold-0 point inverses over q0's bits: x = c·ω^{q0} ⇒ factors ω^{-2^i}.
    let invx_factors: Vec<FE> = (0..shape::QUERY_BITS)
        .map(|i| omega_inv.pow(1u64 << i))
        .collect();
    // Fold-1 over j = q0 mod 8: y = c²·ω^{2j} ⇒ factors ω^{-2·2^i}, scale c⁻².
    let invy_factors: Vec<FE> = (0..3).map(|i| omega_inv.pow(2u64 << i)).collect();
    let offset2_inv = offset_inv.square();
    // Terminal point y₂ = c⁴·ω^{4j}.
    let y2_factors: Vec<FE> = (0..3).map(|i| omega.pow(4u64 << i)).collect();
    let offset4 = offset.square().square();

    let mut b = LfmBuilder::new();
    let commits = b.declare_arena(4);
    let opens = b.declare_arena((shape::NUM_QUERIES * shape::WORDS_PER_QUERY) as u32);

    let mut sponge = SpongeVar::new(&mut b);
    let main_root = b.hint_word(commits, 0);
    sponge.absorb(&mut b, main_root);
    let alpha = sponge.squeeze_ext(&mut b);
    let zeta0 = sponge.squeeze_ext(&mut b);
    let l1_root = b.hint_word(commits, 1);
    sponge.absorb(&mut b, l1_root);
    let zeta1 = sponge.squeeze_ext(&mut b);
    let t0w = b.hint_word(commits, 2);
    let t1w = b.hint_word(commits, 3);
    // The terminal coefficients are field DATA, not digests, so they enter the
    // transcript through the leaf encoding — the same rule the trees follow.
    sponge.absorb_felts(&mut b, t0w);
    sponge.absorb_felts(&mut b, t1w);
    let t0 = t0w.as_ext();
    let t1 = t1w.as_ext();

    // Hoisted reference lanes for the per-query root comparisons.
    let main_root_lanes = b.unpack(main_root);
    let l1_root_lanes = b.unpack(l1_root);

    for q in 0..shape::NUM_QUERIES {
        let off = (q * shape::WORDS_PER_QUERY) as u32;
        let bits = sponge.squeeze_bits(&mut b, shape::QUERY_BITS); // q0 = b0..b3
        let zero_bit = b.bit_const(false);
        let one_bit = b.bit_const(true);
        let path_a = [bits[1], bits[2], bits[3], zero_bit];
        let path_b = [bits[1], bits[2], bits[3], one_bit];

        // Main-tree opening A (rows 2·l_A, 2·l_A+1 with l_A = q0 >> 1).
        let row_a_even = b.hint_word(opens, off);
        let row_a_odd = b.hint_word(opens, off + 1);
        let leaf_a = edsl::leaf_hash_pair(&mut b, row_a_even, row_a_odd);
        let sibs_a: Vec<Cell> = (0..4).map(|i| b.hint_word(opens, off + 2 + i)).collect();
        let root_a = edsl::merkle_walk(&mut b, leaf_a, &path_a, &sibs_a);
        edsl::assert_word_eq_lanes(&mut b, root_a.as_cell(), &main_root_lanes);

        // Main-tree opening B (leaf l_A + 8, i.e. rows q0+16's pair).
        let row_b_even = b.hint_word(opens, off + 6);
        let row_b_odd = b.hint_word(opens, off + 7);
        let leaf_b = edsl::leaf_hash_pair(&mut b, row_b_even, row_b_odd);
        let sibs_b: Vec<Cell> = (0..4).map(|i| b.hint_word(opens, off + 8 + i)).collect();
        let root_b = edsl::merkle_walk(&mut b, leaf_b, &path_b, &sibs_b);
        edsl::assert_word_eq_lanes(&mut b, root_b.as_cell(), &main_root_lanes);

        // Row parity: q0 and q0+16 share bit 0.
        let (row_a, _) = b.select(bits[0], row_a_even, row_a_odd);
        let (row_b, _) = b.select(bits[0], row_b_even, row_b_odd);

        // g0 at the two points: α-combination of the opened row columns.
        let la = b.unpack(row_a);
        let lo = edsl::horner_ext(
            &mut b,
            alpha,
            &[
                la[0].as_ext(),
                la[1].as_ext(),
                la[2].as_ext(),
                la[3].as_ext(),
            ],
        );
        let lb = b.unpack(row_b);
        let hi = edsl::horner_ext(
            &mut b,
            alpha,
            &[
                lb[0].as_ext(),
                lb[1].as_ext(),
                lb[2].as_ext(),
                lb[3].as_ext(),
            ],
        );

        // Fold 0 → must equal the opened g1[q0].
        let inv_x = edsl::pow_bits(&mut b, &bits, &invx_factors, offset_inv);
        let v1 = edsl::fri_fold(&mut b, lo, hi, zeta0, inv_x);

        let l1_lo = b.hint_word(opens, off + 12);
        let l1_hi = b.hint_word(opens, off + 13);
        let l1_leaf = edsl::leaf_hash_pair(&mut b, l1_lo, l1_hi);
        let l1_sibs: Vec<Cell> = (0..3).map(|i| b.hint_word(opens, off + 14 + i)).collect();
        let l1_path = [bits[0], bits[1], bits[2]];
        let l1_root_c = edsl::merkle_walk(&mut b, l1_leaf, &l1_path, &l1_sibs);
        edsl::assert_word_eq_lanes(&mut b, l1_root_c.as_cell(), &l1_root_lanes);

        let (g1_at_q0, _) = b.select(bits[3], l1_lo, l1_hi);
        b.assert_eq_ext(v1, g1_at_q0.as_ext());

        // Fold 1 → must equal the terminal polynomial at y₂.
        let inv_y = edsl::pow_bits(&mut b, &bits[0..3], &invy_factors, offset2_inv);
        let v2 = edsl::fri_fold(&mut b, l1_lo.as_ext(), l1_hi.as_ext(), zeta1, inv_y);

        let y2 = edsl::pow_bits(&mut b, &bits[0..3], &y2_factors, offset4);
        let t1y = b.emul_base(t1, y2);
        let t_eval = b.eadd(t0, t1y);
        b.assert_eq_ext(v2, t_eval);
    }

    b.public(main_root);
    b.public(l1_root);
    b.finish()
}

pub fn fri_toy_program() -> LfmProgram {
    compile(fri_toy_program_source())
}
