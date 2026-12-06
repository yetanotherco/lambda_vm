//! Registered programs are deterministic. Arena values can vary while compiled instructions, column
//! groups and program identities stay fixed. Every constructor that emits a hash names it:
//! `WrapHash::default()` is `Blake3`, but none relies on the default.

use crate::tables::types::{FE, FEE};

use super::builder::{Cell, LfmBuilder, LfmProgramSource};
use super::compiler::{LfmProgram, compile};
use super::edsl::WrapHash;

/// Exercise the machine's arithmetic, bit decomposition, selects, hints and public output.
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

    // Public output: the selected words and one ALU result.
    b.public(l2);
    b.public(h[3]);
    b.public(m.as_cell());

    b.finish()
}

pub fn trivial_program() -> LfmProgram {
    compile(trivial_program_source())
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

/// Second absorb: 136 bytes, chosen so the segment it lands in (32
/// reversed-digest bytes + 136) needs several hash blocks — the multi-block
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
/// This instrument names its hash directly. The script is a BYTE sponge: the
/// table above is denominated in 32- and 136-byte segments and in which rate
/// block each squeeze lands in, none of which is a statement a felt sponge can
/// be right or wrong about. Exporting it is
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

// ============ R1e slices c+d: the epoch statement and Phase A ============

/// Public-output length of the acceptance shape. Deliberately NOT a multiple of
/// four: an epoch's public output is collected one byte per COMMIT op, so the
/// unaligned case is the general one and the acceptance must exercise it.
pub const STMT_PUBLIC_OUTPUT_LEN: usize = 14;

/// Whether each of the acceptance shape's sub-proofs is preprocessed. Mixed on
/// purpose: the verifier absorbs a preprocessed commitment only for the airs
/// that have one, so a replay that absorbs unconditionally must diverge.
pub const STMT_PREPROCESSED: [bool; 3] = [true, false, true];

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
