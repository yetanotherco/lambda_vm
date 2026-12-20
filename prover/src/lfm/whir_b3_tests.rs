//! The in-guest WHIR verifier's 7-round BLAKE3 arm, against the host.
//!
//! The host is `multilinear::whir_hash`: commitments under
//! `Blake3Std`, the transcript `DefaultTranscript<_, Blake3StdTranscriptHash>`,
//! and the grind `is_valid_nonce::<Blake3Std>`. Every gate here runs the same
//! inputs through a [`WrapHash::Blake3`] builder's emitters and through the host
//! functions themselves, and compares what came out. Executed, not proved: the
//! programs run on the executor, whose BLAKE3 rows compute the default build's
//! seven rounds.

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
use crypto::hash::blake3::Blake3Std;

use crate::tables::types::{FE, FEE, GoldilocksExtension};

use super::builder::{Bit, Ext, Felt, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::edsl::{WrapDigest, WrapHash};
use super::executor::execute;
use super::instr::Instr;
use super::validator::validate;
use super::whir_transcript::{WhirTranscript, emit_grind_check};
use super::whir_transcript_kats::{Observed, Script, Step, bytes_from, ext_from, run_with};
use super::word::{LfmWord, ext_word, word_as_ext};

type HostTranscript = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;

std::thread_local! {
    /// Whether this thread's programs take the lean tables' rows
    /// ([`LfmBuilder::with_b3_lean`]): each gate runs under both lowerings.
    static LEAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` under the lean lowering, the one BLAKE3 the machine has, with the
/// lowering's name.
fn under_lean(mut f: impl FnMut(&str)) {
    LEAN.with(|c| c.set(true));
    f("lean");
    LEAN.with(|c| c.set(false));
}

fn builder() -> LfmBuilder {
    LfmBuilder::new()
        .with_wrap_hash(WrapHash::Blake3)
        .with_b3_lean(LEAN.with(std::cell::Cell::get))
}

fn run_program(program: &LfmProgram, arenas: &[Vec<LfmWord>]) -> Vec<LfmWord> {
    let exec = execute(program, arenas).expect("the replay must execute");
    exec.public_words.iter().map(|(_, word)| *word).collect()
}

/// A byte digest's 32 bytes from its two published words: lane `h` of word `w`
/// is the little-endian `u32` of bytes `4(4w + h)..`.
fn digest_bytes(words: &[LfmWord]) -> [u8; 32] {
    assert_eq!(words.len(), 2, "a BLAKE3 digest is two words");
    let mut out = [0u8; 32];
    for (w, word) in words.iter().enumerate() {
        for (h, lane) in word.iter().enumerate() {
            let v = u32::try_from(lane.canonical()).expect("a digest lane is a u32");
            out[4 * (4 * w + h)..4 * (4 * w + h) + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// A 32-byte digest as the two arena words a hinted root occupies.
fn digest_words(bytes: &[u8; 32]) -> [LfmWord; 2] {
    core::array::from_fn(|w| {
        core::array::from_fn(|h| {
            let at = 4 * (4 * w + h);
            FE::from(u64::from(u32::from_le_bytes(
                bytes[at..at + 4].try_into().expect("four bytes"),
            )))
        })
    })
}

/// The lean field tables' cells for `program`, which
/// `airs::lfm_chip_census` does not count (it lists the LFM chips;
/// the lean tables are apart): `LEAN_MUX` (a lean BLAKE3 program's one-output
/// selects, 13 value columns), and under the indexed cap read `LEAN_CAP` (one
/// row a cap node) and `LEAN_CAP_READ` (one row a read). Every census that
/// prices a leaf's field side adds these.
pub(crate) struct LeanMuxCells {
    /// Value cells at the table's padded heights (its chunks).
    pub padded_main: u64,
    /// LogUp columns at the padded heights, one a pair of interactions.
    pub padded_aux: u64,
    /// Value cells at the real rows.
    pub real_main: u64,
    /// LogUp columns at the real rows.
    pub real_aux: u64,
}

pub(crate) fn lean_mux_cells(program: &LfmProgram) -> LeanMuxCells {
    use super::b3l_tables::B3lShape;
    use super::chips::{cap, cap_read, mux};
    let shape = B3lShape::of_program(program);
    // A program with no compression has no lean table, so none of these rows.
    let lean = !shape.is_empty();
    let g = &program.groups;
    // (padded chunks, real rows, value columns, LogUp columns) of each lean
    // field table: the one-output selects, the cap tables, the cap reads.
    let tables = [
        (
            &shape.muxes,
            g.mux.real_rows,
            mux::cols::NUM_COLUMNS - super::layout::mux::PREP_WIDTH,
            mux::bus_interactions().len().div_ceil(2),
        ),
        (
            &shape.caps,
            g.cap.real_rows,
            cap::cols::NUM_COLUMNS - super::layout::cap::PREP_WIDTH,
            cap::bus_interactions().len().div_ceil(2),
        ),
        (
            &shape.cap_reads,
            g.cap_read.real_rows,
            cap_read::cols::NUM_COLUMNS - super::layout::cap_read::PREP_WIDTH,
            cap_read::bus_interactions().len().div_ceil(2),
        ),
    ];
    let mut cells = LeanMuxCells {
        padded_main: 0,
        padded_aux: 0,
        real_main: 0,
        real_aux: 0,
    };
    for (chunks, real, main, aux) in tables {
        let padded: u64 = chunks.iter().map(|&rows| rows as u64).sum();
        let real = if lean { real as u64 } else { 0 };
        cells.padded_main += padded * main as u64;
        cells.padded_aux += padded * aux as u64;
        cells.real_main += real * main as u64;
        cells.real_aux += real * aux as u64;
    }
    cells
}

fn publish_digest(b: &mut LfmBuilder, d: WrapDigest) {
    for cell in d.iter() {
        b.public(*cell);
    }
}

/// Instructions of each hash kind a program emits: (lean BLAKE3 rows, every
/// other hash row). The lean compression is the machine's one hash
/// instruction, so the second is always zero.
fn hash_rows(program: &LfmProgram) -> (usize, usize) {
    let lean = program
        .instrs
        .iter()
        .filter(|i| matches!(i, Instr::B3l(_)))
        .count();
    (lean, 0)
}

// ---------------------------------------------------------------------------
// The transcript: the four sequence scripts, replayed under BLAKE3.
// ---------------------------------------------------------------------------

fn runtime_inputs(script: &Script) -> Vec<FEE> {
    script
        .steps
        .iter()
        .filter_map(|step| match step {
            Step::AbsorbExt { seed } => Some(ext_from(*seed)),
            _ => None,
        })
        .collect()
}

struct Emitted {
    program: LfmProgram,
    ext_count: usize,
    u64_bits: Vec<usize>,
}

fn emit_script(script: &Script) -> Emitted {
    let inputs = runtime_inputs(script);
    let mut b = builder();
    let arena = b.declare_arena(inputs.len().max(1) as u32);
    let hinted: Vec<Ext> = (0..inputs.len())
        .map(|index| b.hint_word(arena, index as u32).as_ext())
        .collect();
    let mut transcript = WhirTranscript::for_builder(&mut b);
    let mut next_input = 0usize;
    let mut sampled: Vec<Ext> = Vec::new();
    let mut drawn: Vec<Vec<Bit>> = Vec::new();
    let mut u64_bits: Vec<usize> = Vec::new();
    for step in script.steps {
        match *step {
            Step::AbsorbBytes { seed, len } => {
                transcript.absorb_const_bytes(&bytes_from(seed, len));
            }
            Step::AbsorbExt { .. } => {
                transcript.absorb_ext(&mut b, hinted[next_input]);
                next_input += 1;
            }
            Step::SampleExt => sampled.push(transcript.sample_ext(&mut b)),
            Step::SampleU64 { bound } => {
                let nbits = bound.trailing_zeros() as usize;
                assert_eq!(bound, 1u64 << nbits, "a power-of-two bound");
                u64_bits.push(nbits);
                drawn.push(transcript.sample_u64_pow2(&mut b, nbits));
            }
        }
    }
    let state = transcript.state_digest(&mut b);
    for value in &sampled {
        b.public(value.as_cell());
    }
    for bits in &drawn {
        for bit in bits {
            b.public(bit.as_cell());
        }
    }
    publish_digest(&mut b, state);
    let program = compile(b.finish());
    validate(&program).expect("the replay must be admissible");
    Emitted {
        program,
        ext_count: sampled.len(),
        u64_bits,
    }
}

fn observe(script: &Script, emitted: &Emitted) -> Observed {
    let inputs = runtime_inputs(script);
    let arena: Vec<LfmWord> = if inputs.is_empty() {
        vec![[FE::zero(); 4]]
    } else {
        inputs.iter().map(ext_word).collect()
    };
    let words = run_program(&emitted.program, &[arena]);
    let mut at = 0usize;
    let ext: Vec<FEE> = (0..emitted.ext_count)
        .map(|_| {
            let value = word_as_ext(&words[at]).expect("a published challenge");
            at += 1;
            value
        })
        .collect();
    let u64s: Vec<u64> = emitted
        .u64_bits
        .iter()
        .map(|&nbits| {
            let mut value = 0u64;
            for bit in 0..nbits {
                if words[at][0] == FE::one() {
                    value |= 1 << bit;
                }
                at += 1;
            }
            value
        })
        .collect();
    let state = digest_bytes(&words[at..at + 2]);
    Observed { ext, u64s, state }
}

/// ★ THE TRANSCRIPT GATE. The four sequence scripts (order, width and padding,
/// chain advance, sampler offset), replayed by a BLAKE3 builder's
/// [`WhirTranscript`] and by `DefaultTranscript<_, Blake3StdTranscriptHash>`:
/// every extension challenge, every bounded draw, and the state left at the end
/// must agree. The state is a function of the whole segment history, so a
/// wrong reversal, a missing re-absorb or a misplaced byte moves it.
#[test]
fn the_blake3_arm_replays_the_blake3_std_transcript() {
    under_lean(|_lowering| {
        for script in super::whir_transcript_kats::scripts() {
            let emitted = emit_script(script);
            let machine = observe(script, &emitted);
            let host = run_with::<Blake3StdTranscriptHash>(script);
            assert_eq!(machine.ext, host.ext, "{}: challenges", script.name);
            assert_eq!(machine.u64s, host.u64s, "{}: bounded draws", script.name);
            assert_eq!(machine.state, host.state, "{}: state", script.name);
            let (blake3, other) = hash_rows(&emitted.program);
            assert!(blake3 > 0, "{}: the arm hashes with BLAKE3", script.name);
            assert_eq!(other, 0, "{}: and with nothing else", script.name);
        }
    });
}

/// ★ The runtime absorbs a verifier makes beyond the scripts': a 32-byte root
/// as two hinted words of `u32` lanes, an extension element, and a nonce's
/// eight big-endian bytes, each between draws, against the host's
/// `append_bytes(root)`, `append_field_element`, `append_bytes(nonce_be)`.
#[test]
fn roots_values_and_nonces_enter_as_the_host_absorbs_them() {
    under_lean(|_lowering| {
        let root: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(5));
        let root2: [u8; 32] = core::array::from_fn(|i| 0xFF - (i as u8).wrapping_mul(11));
        let value = ext_from(0xABCD_EF01);
        // A nonce whose two halves differ in every byte: a swapped half or a
        // little-endian render moves the stream.
        let nonce = 0x0123_4567_89AB_CDEFu64;

        let mut host = HostTranscript::new(&[]);
        host.append_bytes(b"lead");
        host.append_bytes(&root);
        let h0 = host.sample_field_element();
        host.append_field_element(&value);
        host.append_bytes(&nonce.to_be_bytes());
        let h1 = host.sample_field_element();
        let hq = host.sample_u64(1 << 21);
        host.append_bytes(&root2);
        let h2 = host.sample_field_element();
        let hstate = host.state();

        let mut b = builder();
        let arena = b.declare_arena(6);
        let r0 = b.hint_word(arena, 0);
        let r1 = b.hint_word(arena, 1);
        let v = b.hint_word(arena, 2).as_ext();
        let n = b.hint_felt(arena, 3);
        let s0 = b.hint_word(arena, 4);
        let s1 = b.hint_word(arena, 5);
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"lead");
        t.absorb_root(&mut b, WrapDigest::from_pair(r0, r1));
        let m0 = t.sample_ext(&mut b);
        t.absorb_ext(&mut b, v);
        t.absorb_nonce(&mut b, n);
        let m1 = t.sample_ext(&mut b);
        let mq = t.sample_u64_pow2(&mut b, 21);
        let lanes = [b.unpack(s0), b.unpack(s1)];
        t.absorb_digest_lanes(&mut b, &lanes);
        let m2 = t.sample_ext(&mut b);
        let mstate = t.state_digest(&mut b);
        for e in [m0, m1, m2] {
            b.public(e.as_cell());
        }
        for bit in &mq {
            b.public(bit.as_cell());
        }
        publish_digest(&mut b, mstate);
        let program = compile(b.finish());
        validate(&program).expect("admissible");

        let [w0, w1] = digest_words(&root);
        let [w2, w3] = digest_words(&root2);
        let arena_words = vec![
            w0,
            w1,
            ext_word(&value),
            [FE::from(nonce), FE::zero(), FE::zero(), FE::zero()],
            w2,
            w3,
        ];
        let words = run_program(&program, &[arena_words]);
        let got: Vec<FEE> = (0..3)
            .map(|i| word_as_ext(&words[i]).expect("ext"))
            .collect();
        assert_eq!(got, vec![h0, h1, h2], "the challenges after each absorb");
        let mut q = 0u64;
        for bit in 0..21 {
            if words[3 + bit][0] == FE::one() {
                q |= 1 << bit;
            }
        }
        assert_eq!(q, hq, "the bounded draw");
        assert_eq!(digest_bytes(&words[24..26]), hstate, "the state");
    });
}

/// A root whose two hinted words are swapped is a different 32 bytes: the
/// challenge after it moves. (The words are the digest's byte order, not a set.)
#[test]
fn a_root_absorbed_with_its_words_swapped_moves_the_challenge() {
    under_lean(|_lowering| {
        let root: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(3));
        let mut host = HostTranscript::new(&[]);
        host.append_bytes(&root);
        let want = host.sample_field_element();

        let mut b = builder();
        let arena = b.declare_arena(2);
        let r0 = b.hint_word(arena, 0);
        let r1 = b.hint_word(arena, 1);
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_root(&mut b, WrapDigest::from_pair(r0, r1));
        let e = t.sample_ext(&mut b);
        b.public(e.as_cell());
        let program = compile(b.finish());
        let [w0, w1] = digest_words(&root);
        let honest = run_program(&program, &[vec![w0, w1]]);
        assert_eq!(word_as_ext(&honest[0]), Some(want));
        let swapped = run_program(&program, &[vec![w1, w0]]);
        assert_ne!(word_as_ext(&swapped[0]), Some(want));
    });
}

/// A constant run that ends off a 4-byte boundary (a statement's odd-length
/// field) followed by runtime values: the byte sponge has no boundary, so the
/// segment is spliced and the stream is the host's.
#[test]
fn a_runtime_value_after_an_odd_constant_run_is_the_hosts_stream() {
    under_lean(|_lowering| {
        let root: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(41).wrapping_add(9));
        let value = ext_from(0x5151_7272);
        for lead in [1usize, 2, 3, 5, 7] {
            let prefix = bytes_from(0x33, lead);
            let mut host = HostTranscript::new(&[]);
            host.append_bytes(&prefix);
            host.append_bytes(&root);
            host.append_bytes(&prefix[..1]);
            host.append_field_element(&value);
            let want = host.sample_field_element();
            let want_state = host.state();

            let mut b = builder();
            let arena = b.declare_arena(3);
            let r0 = b.hint_word(arena, 0);
            let r1 = b.hint_word(arena, 1);
            let v = b.hint_word(arena, 2).as_ext();
            let mut t = WhirTranscript::for_builder(&mut b);
            t.absorb_const_bytes(&prefix);
            t.absorb_root(&mut b, WrapDigest::from_pair(r0, r1));
            t.absorb_const_bytes(&prefix[..1]);
            t.absorb_ext(&mut b, v);
            let e = t.sample_ext(&mut b);
            let st = t.state_digest(&mut b);
            b.public(e.as_cell());
            publish_digest(&mut b, st);
            let program = compile(b.finish());
            validate(&program).expect("admissible");
            let [w0, w1] = digest_words(&root);
            let out = run_program(&program, &[vec![w0, w1, ext_word(&value)]]);
            assert_eq!(
                word_as_ext(&out[0]),
                Some(want),
                "{lead} lead bytes: the draw"
            );
            assert_eq!(
                digest_bytes(&out[1..3]),
                want_state,
                "{lead} lead bytes: the state"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// The grind: `is_valid_nonce::<Blake3Std>` over the transcript state.
// ---------------------------------------------------------------------------

/// A program that absorbs `seed_felts` hinted felts, grinds at `bits` with a
/// hinted nonce, and publishes the transcript state afterwards.
fn grind_program(seed_felts: usize, bits: u8) -> LfmProgram {
    let mut b = builder();
    let arena = b.declare_arena((seed_felts + 1) as u32);
    let felts: Vec<Felt> = (0..seed_felts)
        .map(|index| b.hint_felt(arena, index as u32))
        .collect();
    let nonce = b.hint_felt(arena, seed_felts as u32);
    let mut transcript = WhirTranscript::for_builder(&mut b);
    transcript.absorb_felts(&mut b, &felts);
    emit_grind_check(&mut b, &mut transcript, bits, nonce);
    let after = transcript.state_digest(&mut b);
    publish_digest(&mut b, after);
    let program = compile(b.finish());
    validate(&program).expect("admissible");
    program
}

/// ★ THE SAMPLER'S DOUBLE MISS. A BLAKE3 coordinate draws two 64-bit
/// candidates and keeps the first below `p`; when both miss (≈ 2⁻⁶⁴, which no
/// squeeze reaches in a test) the host's field rejects the fallback and draws
/// another pair, while the machine has no execution. Driven here with hinted
/// candidates through `felt_of_candidates`, the selection `sample_felt` emits
/// for every byte-arm draw: at each pattern but both-miss the machine's felt
/// is the host's; at both-miss it has no execution and the host takes the
/// next pair's. The host is `GoldilocksField::sample_field_element_from` over
/// the fixed two-candidate schedule (`candidate_under_fixed_schedule`,
/// `pub(crate)` in `crypto` and transcribed verbatim).
#[test]
fn a_double_miss_has_no_execution_and_every_other_draw_is_the_hosts() {
    use super::transcript_replay::{Candidate, felt_of_candidates};
    use super::word::base_word;
    use crate::tables::types::GoldilocksField;
    use math::field::traits::{HasDefaultTranscript, IsPrimeField};
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    fn fixed(n: usize, next: &mut impl FnMut() -> u64) -> u64 {
        let mut chosen: Option<u64> = None;
        let mut last = 0u64;
        for _ in 0..n {
            let candidate = next();
            last = candidate;
            if chosen.is_none() && GoldilocksField::candidate_in_range(candidate) {
                chosen = Some(candidate);
            }
        }
        chosen.unwrap_or(last)
    }
    // The host: the pair, then (only on a double miss) a second pair.
    let host = |pair: [u64; 2], redraw: [u64; 2]| -> (u64, usize) {
        let stream = [pair[0], pair[1], redraw[0], redraw[1]];
        let mut used = 0usize;
        let mut next = || {
            let c = stream[used];
            used += 1;
            c
        };
        let value = GoldilocksField::sample_field_element_from(|| fixed(2, &mut next));
        (GoldilocksField::canonical(value.value()), used)
    };
    let machine = |pair: [u64; 2]| -> Option<u64> {
        let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
        let arena = b.declare_arena(4);
        let candidates: Vec<Candidate> = (0..2)
            .map(|i| Candidate {
                lo: b.hint_felt(arena, 2 * i),
                hi: b.hint_felt(arena, 2 * i + 1),
            })
            .collect();
        let felt = felt_of_candidates(&mut b, &candidates);
        b.public(felt.as_cell());
        let program = compile(b.finish());
        validate(&program).expect("admissible");
        let words: Vec<LfmWord> = pair
            .iter()
            .flat_map(|c| [*c & 0xFFFF_FFFF, *c >> 32])
            .map(|half| base_word(FE::from(half)))
            .collect();
        execute(&program, &[words])
            .ok()
            .map(|e| GoldilocksField::canonical(e.public_words[0].1[0].value()))
    };
    let redraw = [P + 99, 42];
    for (pair, what) in [
        ([7, 9], "both in range: the first"),
        ([P + 5, 9], "the first misses: the second"),
        ([7, P + 5], "the second misses: the first"),
        ([P - 1, P], "the boundary: p - 1 is in range"),
        ([P, P - 1], "p misses: the second"),
        ([u64::MAX, 0], "the largest misses: zero"),
    ] {
        let (want, used) = host(pair, redraw);
        assert_eq!(used, 2, "{what}: the host draws one pair");
        assert_eq!(
            machine(pair),
            Some(want),
            "{what}: the machine's felt is the host's"
        );
    }
    for pair in [[P + 5, P + 11], [P, P], [u64::MAX, P]] {
        let (want, used) = host(pair, redraw);
        assert_eq!(
            (want, used),
            (42, 4),
            "{pair:x?}: the host draws a second pair and takes its first in range"
        );
        assert_eq!(
            machine(pair),
            None,
            "{pair:x?}: both candidates miss, so the machine has no execution"
        );
    }
}

/// ★ THE GRIND GATE AND ITS TAMPER ARM. At several factors the machine accepts
/// the host's own smallest valid nonce, leaves the host's transcript after
/// absorbing it, and refuses to execute on every nonce
/// `is_valid_nonce::<Blake3Std>` rejects.
#[test]
fn the_blake3_grind_accepts_what_the_host_accepts_and_refuses_the_rest() {
    under_lean(|_lowering| {
        let seed_felts = 5usize;
        let values: Vec<FE> = (0..seed_felts)
            .map(|i| FE::from(0xFFFF_FFFF_0000_0000u64 - 977 * i as u64))
            .collect();
        for bits in [1u8, 7, 8, 13] {
            let mut host = HostTranscript::new(&[]);
            for value in &values {
                host.append_bytes(&value.canonical().to_be_bytes());
            }
            let seed = host.state();
            let nonce = crypto::grinding::generate_nonce_smallest::<Blake3Std>(&seed, bits)
                .expect("a nonce exists at these factors");
            assert!(crypto::grinding::is_valid_nonce::<Blake3Std>(
                &seed, nonce, bits
            ));

            let program = grind_program(seed_felts, bits);
            let (blake3, other) = hash_rows(&program);
            assert!(blake3 > 0);
            assert_eq!(other, 0, "the grind hashes with BLAKE3 alone");
            let mut arena: Vec<LfmWord> = values
                .iter()
                .map(|v| [*v, FE::zero(), FE::zero(), FE::zero()])
                .collect();
            arena.push([FE::from(nonce), FE::zero(), FE::zero(), FE::zero()]);
            let words = run_program(&program, &[arena.clone()]);
            host.append_bytes(&nonce.to_be_bytes());
            assert_eq!(
                digest_bytes(&words[..2]),
                host.state(),
                "{bits} bits: after the grind the machine's transcript is the host's"
            );

            let mut refused = 0usize;
            for candidate in 0..48u64 {
                if crypto::grinding::is_valid_nonce::<Blake3Std>(&seed, candidate, bits) {
                    continue;
                }
                let mut forged = arena.clone();
                forged[seed_felts] = [FE::from(candidate), FE::zero(), FE::zero(), FE::zero()];
                assert!(
                    execute(&program, &[forged]).is_err(),
                    "{bits} bits, nonce {candidate}: the host rejects it, so must the machine"
                );
                refused += 1;
            }
            if bits >= 7 {
                assert!(
                    refused >= 40,
                    "{bits} bits: only {refused} rejects exercised"
                );
            }
            println!("BLAKE3 grind at {bits:>2} bits: nonce {nonce} accepted, {refused} refused");
        }
    });
}

/// `bits == 0` emits nothing at all, as on the host (no state read, no
/// nonce absorb): the program equals one with no grind call.
#[test]
fn a_zero_bit_blake3_grind_touches_nothing() {
    under_lean(|_lowering| {
        let with_zero = grind_program(4, 0);
        let mut b = builder();
        let arena = b.declare_arena(5);
        let felts: Vec<Felt> = (0..4).map(|index| b.hint_felt(arena, index)).collect();
        let _unused = b.hint_felt(arena, 4);
        let mut transcript = WhirTranscript::for_builder(&mut b);
        transcript.absorb_felts(&mut b, &felts);
        let state = transcript.state_digest(&mut b);
        publish_digest(&mut b, state);
        let without = compile(b.finish());
        assert_eq!(with_zero.instrs.len(), without.instrs.len());
    });
}

/// The grind's state seed is the transcript's, so an absorb the host did not
/// make before the grind refuses the host's nonce (the seed moved).
#[test]
fn a_grind_over_another_state_refuses_the_hosts_nonce() {
    under_lean(|_lowering| {
        let bits = 10u8;
        let value = FE::from(0x1234_5678u64);
        let mut host = HostTranscript::new(&[]);
        host.append_bytes(&value.canonical().to_be_bytes());
        let seed = host.state();
        let nonce = crypto::grinding::generate_nonce_smallest::<Blake3Std>(&seed, bits)
            .expect("a nonce at ten bits");

        let mut b = builder();
        let arena = b.declare_arena(2);
        let felt = b.hint_felt(arena, 0);
        let n = b.hint_felt(arena, 1);
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_felts(&mut b, &[felt]);
        // The extra absorb: four constant bytes the host never appended (whole
        // `u32` halves, so the nonce after them stays on the byte arm's 4-byte
        // grid).
        t.absorb_const_bytes(&[0; 4]);
        emit_grind_check(&mut b, &mut t, bits, n);
        let program = compile(b.finish());
        let arena_words = vec![
            [value, FE::zero(), FE::zero(), FE::zero()],
            [FE::from(nonce), FE::zero(), FE::zero(), FE::zero()],
        ];
        // ≈ 2^-10 that the host's nonce is also valid for the other seed; this
        // seed and value are fixed, so the outcome is deterministic.
        assert!(
            execute(&program, &[arena_words]).is_err(),
            "the nonce was ground for another state"
        );
    });
}

// ---------------------------------------------------------------------------
// One chain: `whir_chain::verify` over `whir_hash`, emitted and executed.
// ---------------------------------------------------------------------------

mod chain {
    use multilinear::mle::Mle;
    use multilinear::whir::Domain;
    use multilinear::whir_chain::{
        CapPolicy, ChainConfig, ChainProof, RoundOpenings, commit, prove, verify,
    };

    use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

    use super::super::builder::{Ext, LfmBuilder};
    use super::super::compiler::{LfmProgram, compile};
    use super::super::edsl::{WrapDigest, WrapHash};
    use super::super::executor::execute;
    use super::super::validator::validate;
    use super::super::whir_chain::{
        ChainShape, RoundStorage, byte_digest_words, emit_verify_weighted, push_round_words,
        round_words,
    };
    use super::super::whir_open::RootLanes;
    use super::super::whir_poly::emit_eq_eval;
    use super::super::whir_transcript::WhirTranscript;
    use super::super::word::{LfmWord, ext_word};
    use super::{HostTranscript, builder, hash_rows};

    type F = GoldilocksField;
    type E = GoldilocksExtension;

    pub(super) fn pseudo_mle(num_vars: usize, seed: u64) -> Mle<F> {
        let vals = (0..1usize << num_vars)
            .map(|i| {
                let mixed = (i as u64)
                    .wrapping_mul(0x2545_F491_4F6C_DD1D)
                    .wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                // Some values near the top of the field, whose big-endian bytes
                // start 0xFF FF FF FF: a lane mix-up shows there first.
                if i % 7 == 3 {
                    FE::from(0xFFFF_FFFF_0000_0000u64 - (mixed >> 40))
                } else {
                    FE::from(mixed >> 13)
                }
            })
            .collect();
        Mle::new(vals).expect("a cube")
    }

    fn point(num_vars: usize) -> Vec<FEE> {
        (0..num_vars)
            .map(|i| {
                crate::tables::types::fee3([
                    FE::from(101 + i as u64),
                    FE::from(7 * i as u64 + 3),
                    FE::from(i as u64 + 1),
                ])
            })
            .collect()
    }

    pub(super) struct Fixture {
        cfg: ChainConfig,
        pub(super) proof: ChainProof<F, E>,
        z: Vec<FEE>,
        y: FEE,
        root: [u8; 32],
        domain: Domain<F>,
        pub(super) shape: ChainShape,
    }

    /// One chain proved over `whir_hash`, accepted by the host.
    pub(super) fn fixture(num_vars: usize, cfg: ChainConfig) -> Fixture {
        let f = pseudo_mle(num_vars, 11);
        let z = point(num_vars);
        let y = f.evaluate_in::<E>(&z).expect("f takes its own point");
        let (commitment, domain) = commit::<F>(&f, &cfg, true).expect("the polynomial commits");
        let mut proving = HostTranscript::new(&[]);
        let proof = prove::<F, E, _>(&f, &z, &commitment, &domain, &cfg, &mut proving)
            .expect("the chain proves");
        let root = commitment.root();
        let fx = Fixture {
            cfg,
            proof,
            z,
            y,
            root,
            domain,
            shape: ChainShape::for_hash(&cfg, num_vars, WrapHash::Blake3),
        };
        assert!(
            host_accepts(&fx, &fx.proof),
            "the host accepts its own proof"
        );
        fx
    }

    pub(super) fn host_accepts(f: &Fixture, proof: &ChainProof<F, E>) -> bool {
        let mut t = HostTranscript::new(&[]);
        verify::<F, E, _>(proof, &f.root, &f.z, f.y, &f.domain, &f.cfg, &mut t).is_ok()
    }

    /// `z`, `y`, the root (two words), the final value, then the rounds.
    pub(super) fn program(shape: &ChainShape) -> LfmProgram {
        program_with(builder(), shape)
    }

    /// [`program`] on the builder `b`.
    fn program_with(mut b: LfmBuilder, shape: &ChainShape) -> LfmProgram {
        let head = (shape.num_vars + 4) as u32;
        let total = head
            + (0..shape.rounds())
                .map(|r| round_words(shape, r))
                .sum::<u32>();
        let arena = b.declare_arena(total);
        let mut transcript = WhirTranscript::for_builder(&mut b);
        let z: Vec<Ext> = (0..shape.num_vars)
            .map(|i| b.hint_word(arena, i as u32).as_ext())
            .collect();
        let n = shape.num_vars as u32;
        let y = b.hint_word(arena, n).as_ext();
        let r0 = b.hint_word(arena, n + 1);
        let r1 = b.hint_word(arena, n + 2);
        let root = RootLanes::unpack(&mut b, WrapDigest::from_pair(r0, r1));
        let final_value = b.hint_word(arena, n + 3).as_ext();
        let storage = RoundStorage::hint(&mut b, arena, head, shape);
        let (current, next) = storage.openings();
        let wires = storage.wires(&current, &next);
        let domain = Domain::<F>::new(shape.domain_log[0]).expect("the first domain");
        emit_verify_weighted(
            &mut b,
            &mut transcript,
            &wires,
            root,
            final_value,
            y,
            shape,
            &domain,
            |b, alphas| emit_eq_eval(b, &z, alphas),
        );
        let program = compile(b.finish());
        validate(&program).expect("the BLAKE3 chain leg is admissible");
        program
    }

    pub(super) fn arena(f: &Fixture, proof: &ChainProof<F, E>) -> Vec<LfmWord> {
        arena_as(&f.shape, f, proof)
    }

    /// [`arena`] in `shape`'s layout: the same proof under another config.
    fn arena_as(shape: &ChainShape, f: &Fixture, proof: &ChainProof<F, E>) -> Vec<LfmWord> {
        let mut words: Vec<LfmWord> = f.z.iter().map(ext_word).collect();
        words.push(ext_word(&f.y));
        words.extend(byte_digest_words(&f.root));
        words.push(ext_word(&proof.final_value));
        push_round_words(&mut words, shape, proof);
        words
    }

    /// The host's verdict on `proof` under `cfg` and `domain`, with its reason.
    fn host_verdict(
        f: &Fixture,
        cfg: &ChainConfig,
        domain: &Domain<F>,
        proof: &ChainProof<F, E>,
    ) -> Result<(), multilinear::Error> {
        let mut t = HostTranscript::new(&[]);
        verify::<F, E, _>(proof, &f.root, &f.z, f.y, domain, cfg, &mut t)
    }

    fn runs(program: &LfmProgram, words: Vec<LfmWord>) -> bool {
        execute(program, &[words]).is_ok()
    }

    /// The cap height on one production chain under the BLAKE3 base's format
    /// (a single 2^27 polynomial, the final polynomial on, the lean query
    /// check and lowering), priced in CELLS: compressions at the lean tables'
    /// 2,832 cells each, plus the field chips' real rows times their value
    /// columns (and with their LogUp columns at three felts each). The cap's
    /// mux is `2^c − 1` `Select` rows a digest word an opening, so the field
    /// side grows with the cap while the compressions shrink. Emission only.
    /// Prints; asserts that the forms agree with the emission.
    #[test]
    #[ignore = "census: emits six production-shape chain programs"]
    fn the_production_chain_cells_by_cap() {
        use super::super::whir_chain::{ChipRows, LeafQuery, chain_perms};
        use super::super::whir_transcript::SpongeEntry;
        use crate::block_whir::BlockFormat;

        use crate::zf_format::ZfFormat;
        use stark::proof::options::BaseFormat;
        super::LEAN.with(|c| c.set(true));
        let zf = ZfFormat::DEFAULT.with_base(BaseFormat::B3_WHIR);
        let format = BlockFormat {
            zf,
            ..BlockFormat::production()
        };
        let n = zf.whir_stack.get();
        let mut config = format.chain_config(&[(1, n)]);
        config.format.group = multilinear::whir_chain::GroupFold::PerPoly;
        config.format.round0 = multilinear::whir_chain::Round0Trees::Each;
        use super::super::merkle_cap::{CAP_MUX_OVERRIDE, CapMux};
        for (packed, cap) in [CapMux::Plain, CapMux::Packed, CapMux::Indexed]
            .into_iter()
            .flat_map(|p| (3u8..=8).map(move |c| (p, c)))
        {
            CAP_MUX_OVERRIDE.with(|c| c.set(Some(packed)));
            let mut c = config;
            c.format.cap = CapPolicy::Fixed(cap);
            let shape = ChainShape {
                query: LeafQuery::Lean,
                ..ChainShape::for_hash(&c, n, WrapHash::Blake3)
            };
            let leg = program(&shape);
            let (compressions, other) = hash_rows(&leg);
            assert_eq!(other, 0);
            assert_eq!(
                compressions,
                chain_perms(&shape, SpongeEntry::fresh_for(WrapHash::Blake3))
            );
            let chips = super::super::airs::lfm_chip_census(&leg);
            // The lean program's one-output selects are LEAN_MUX rows, outside
            // the chip census: counted with the field side and the selects.
            let muxes = super::lean_mux_cells(&leg);
            let field: u64 = chips
                .iter()
                .map(|c| c.real_rows * c.main_cols as u64)
                .sum::<u64>()
                + muxes.real_main;
            let field_aux: u64 = chips
                .iter()
                .map(|c| c.real_rows * (c.main_cols + 3 * c.aux_cols) as u64)
                .sum::<u64>()
                + muxes.real_main
                + 3 * muxes.real_aux;
            let select: u64 = chips
                .iter()
                .filter(|c| c.name.contains("SELECT"))
                .map(|c| c.real_rows * c.main_cols as u64)
                .sum::<u64>()
                + muxes.real_main;
            let hash = compressions as u64 * 2_832;
            println!(
                "CAP CELLS {packed:?} c={cap}: caps {:?} · {compressions} compressions ({hash} lean cells) · field main \
                 {field} (select {select}; with LogUp {field_aux}) · total {} (with LogUp {}) · rows {:?}",
                shape.caps,
                hash + field,
                hash + field_aux,
                ChipRows::of(&leg)
            );
        }
        CAP_MUX_OVERRIDE.with(|c| c.set(None));
        super::LEAN.with(|c| c.set(false));
    }

    /// The BLAKE3 base's final polynomial on one production chain (a single
    /// 2^27 polynomial at the base's format, under the leaf's lean query
    /// check), emitted with and without it: the instructions and compressions
    /// each program takes. Emission only (no proof: the shape alone fixes the
    /// program). Prints; asserts that the final polynomial saves compressions.
    #[test]
    #[ignore = "census: emits two production-shape chain programs"]
    fn the_production_final_round_costs_its_instructions() {
        use super::super::whir_chain::{LeafQuery, chain_perms};
        use super::super::whir_transcript::SpongeEntry;
        use crate::block_whir::BlockFormat;
        use crate::zf_format::ZfFormat;
        use multilinear::whir_chain::FinalPoly;
        use stark::proof::options::BaseFormat;
        super::under_lean(|lowering| {
            let zf = ZfFormat::DEFAULT.with_base(BaseFormat::B3_WHIR);
            let format = BlockFormat {
                zf,
                ..BlockFormat::production()
            };
            let n = zf.whir_stack.get();
            let mut config = format.chain_config(&[(1, n)]);
            // One polynomial, its own chain: the rounds the final polynomial
            // moves (3 and after) are a run's whatever its width.
            config.format.group = multilinear::whir_chain::GroupFold::PerPoly;
            config.format.round0 = multilinear::whir_chain::Round0Trees::Each;
            let mut counts = Vec::new();
            for final_poly in [config.format.final_poly, FinalPoly::Off] {
                let mut c = config;
                c.format.final_poly = final_poly;
                let shape = ChainShape {
                    query: LeafQuery::Lean,
                    ..ChainShape::for_hash(&c, n, WrapHash::Blake3)
                };
                let leg = program(&shape);
                let (compressions, other) = hash_rows(&leg);
                assert_eq!(other, 0);
                assert_eq!(
                    compressions,
                    chain_perms(&shape, SpongeEntry::fresh_for(WrapHash::Blake3))
                );
                println!(
                    "FINAL ROUND CENSUS {lowering} {final_poly:?}: final {:?} · {} instructions \
                     · {compressions} compressions",
                    shape.final_at,
                    leg.instrs.len()
                );
                counts.push((leg.instrs.len(), compressions));
            }
            let (with, without) = (counts[0], counts[1]);
            println!(
                "FINAL ROUND CENSUS {lowering}: {:+} instructions · {:+} compressions",
                with.0 as i64 - without.0 as i64,
                with.1 as i64 - without.1 as i64
            );
            assert!(
                with.1 < without.1,
                "the final polynomial saves compressions"
            );
        });
    }

    // -----------------------------------------------------------------------
    // The chain refusals no gate above covers: every grind nonce, P2's query
    // nonce, the grind bits, Q and the blowup as verifier constants, the
    // unspent nonce slots, every cap node, the wide first-fold block, the
    // stage-2 encoder, and a production site's config in this posture.
    // -----------------------------------------------------------------------

    fn grind_refused(verdict: &Result<(), multilinear::Error>) -> bool {
        matches!(verdict, Err(multilinear::Error::GrindingRejected { .. }))
    }

    /// Single-bit flips of one nonce, low bit first, until four of them fail
    /// the host's grind (`GrindingRejected`); the machine refuses each of those
    /// four too. A flip passes an 8-bit grind with probability `2^-8`, so a
    /// fixed set of flips can land on one that passes and is then refused
    /// later, for another reason; such a flip is skipped (the machine must
    /// still agree with the host on it), which keeps the test deterministic
    /// and its reason the grind.
    fn check_nonce_flips(
        f: &Fixture,
        cfg: &ChainConfig,
        program: &LfmProgram,
        tag: &str,
        set: impl Fn(&mut ChainProof<F, E>, u64),
    ) {
        const WANT: usize = 4;
        let mut refused = 0;
        for bit in 0..u64::BITS {
            let flip = 1u64 << bit;
            let mut forged = f.proof.clone();
            set(&mut forged, flip);
            let host = host_verdict(f, cfg, &f.domain, &forged);
            assert_eq!(
                runs(program, arena(f, &forged)),
                host.is_ok(),
                "{tag} ^ {flip}: the machine and the host disagree"
            );
            if grind_refused(&host) {
                refused += 1;
                if refused == WANT {
                    return;
                }
            }
        }
        panic!("{tag}: only {refused} of 64 single-bit flips fail the grind, want {WANT}");
    }

    /// The chain at a production site's config (`chain_config_under` at the
    /// default format) under this build's posture: Q and the grind are the
    /// posture's, the host verifies it, the in-guest verifier executes on it,
    /// and a forged final value, query nonce or Merkle sibling is refused by
    /// both.
    #[test]
    #[cfg_attr(
        not(feature = "test-security"),
        ignore = "production posture smoke; box tier"
    )]
    fn a_production_site_blake3_chain_verifies_on_both_sides_and_refuses_forgeries_in_this_posture()
    {
        let num_vars = 10;
        let cfg = crate::multilinear_prove::chain_config_under(
            &crate::zf_format::ZfFormat::DEFAULT,
            &[(1, num_vars)],
        );
        let rounds = (1..=num_vars).map(|m| cfg.rounds(m)).max().unwrap_or(1);
        let (bits, grind) = if crate::security_posture::TEST_POSTURE {
            (
                crate::security_posture::TEST_CHAIN_SECURITY_BITS,
                crate::security_posture::TEST_GRIND_BITS,
            )
        } else {
            (
                crate::multilinear_prove::CHAIN_SECURITY_BITS,
                crate::zf_format::PRODUCTION_WHIR_GRIND_BITS,
            )
        };
        assert_eq!(cfg.grind.query, grind);
        assert_eq!(
            cfg.num_queries,
            multilinear::query_count::num_queries(cfg.log_blowup, rounds, bits, grind)
        );
        let f = fixture(num_vars, cfg);
        let program = program(&f.shape);
        assert!(
            runs(&program, arena(&f, &f.proof)),
            "the untouched proof must execute, or the refusals below prove nothing"
        );
        let mut forged = f.proof.clone();
        forged.final_value += FEE::one();
        assert!(host_verdict(&f, &cfg, &f.domain, &forged).is_err());
        assert!(!runs(&program, arena(&f, &forged)), "the final value");
        check_nonce_flips(&f, &cfg, &program, "a query nonce", |p, x| {
            p.rounds[0].nonces.query ^= x
        });
        let mut forged = f.proof.clone();
        match &mut forged.rounds[0].openings {
            RoundOpenings::Base(p) => p.current[0].proof.merkle_path[0][0] ^= 1,
            _ => unreachable!("round 0 opens base blocks"),
        }
        let host = host_verdict(&f, &cfg, &f.domain, &forged);
        assert!(
            matches!(host, Err(multilinear::Error::OpeningRejected { .. })),
            "a Merkle sibling: the host refuses it at the opening, got {host:?}"
        );
        assert!(!runs(&program, arena(&f, &forged)), "a Merkle sibling");
    }

    /// The production build refuses a chain proved in the test posture (fewer
    /// queries, fewer grind bits) over the same polynomial and point.
    #[test]
    #[ignore = "requires both posture builds; run make test-cross-posture"]
    fn a_blake3_whir_chain_rejects_test_posture() {
        type WireProof = ([u8; 32], Vec<FEE>, FEE, ChainProof<F, E>);
        let num_vars = 10;
        let cfg = crate::multilinear_prove::chain_config_under(
            &crate::zf_format::ZfFormat::DEFAULT,
            &[(1, num_vars)],
        );
        let control = fixture(num_vars, cfg);
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&(
            control.root,
            control.z.clone(),
            control.y,
            control.proof.clone(),
        ))
        .expect("serialize the chain");
        crate::security_posture::exchange_test_proof("blake3_chain", &bytes, |foreign| {
            let (root, z, y, proof): WireProof =
                rkyv::from_bytes::<_, rkyv::rancor::Error>(foreign).expect("decode the TEST chain");
            assert_eq!((root, z, y), (control.root, control.z.clone(), control.y));
            assert!(
                host_verdict(&control, &cfg, &control.domain, &proof).is_err(),
                "production accepted the TEST chain"
            );
        });
    }
}

// ---------------------------------------------------------------------------
// The hashes one at a time: leaf, joint leaf, parent, against the host.
// ---------------------------------------------------------------------------

mod kats {
    use crypto::merkle_tree::backends::blake3_joint::joint_leaf;
    use crypto::merkle_tree::backends::types::BatchBlake3StdBackend;
    use crypto::merkle_tree::traits::IsMerkleTreeBackend;

    use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

    use super::super::builder::Felt;
    use super::super::compiler::compile;
    use super::super::edsl::{self, WrapDigest};
    use super::super::whir_chain::byte_digest_words;
    use super::super::whir_open::{BlockValues, emit_blake3_joint_leaf, emit_block_leaf};
    use super::super::word::{LfmWord, ext_word};
    use super::{builder, digest_bytes, publish_digest, run_program};

    fn felts(n: usize, seed: u64) -> Vec<FE> {
        (0..n as u64)
            .map(|i| {
                if i % 5 == 2 {
                    FE::from(0xFFFF_FFFF_0000_0000u64 - i - seed)
                } else {
                    FE::from(
                        (i + seed)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(13),
                    )
                }
            })
            .collect()
    }

    /// One digest out of a program that hints `words` and emits `emit` over
    /// them.
    fn digest_of(
        words: Vec<LfmWord>,
        emit: impl FnOnce(
            &mut super::super::builder::LfmBuilder,
            &[super::super::builder::Cell],
        ) -> WrapDigest,
    ) -> [u8; 32] {
        let mut b = builder();
        let arena = b.declare_arena(words.len() as u32);
        let cells: Vec<_> = (0..words.len())
            .map(|i| b.hint_word(arena, i as u32))
            .collect();
        let d = emit(&mut b, &cells);
        publish_digest(&mut b, d);
        let program = compile(b.finish());
        let out = run_program(&program, &[words]);
        digest_bytes(&out)
    }

    /// ★ The per-polynomial leaf is `BatchBlake3StdBackend::hash_data`, for a
    /// base block of every width the chains open (2 to 64 values, and an odd
    /// 3 for a partial block) and an extension block (3 felts a value, the
    /// two-wide tail's 48 bytes in one partial block).
    #[test]
    fn the_leaf_is_the_hosts_blake3_std_leaf() {
        super::under_lean(|_lowering| {
            for n in [2usize, 3, 8, 16, 21, 64] {
                let values = felts(n, n as u64);
                let want =
                    <BatchBlake3StdBackend<GoldilocksField> as IsMerkleTreeBackend>::hash_data(
                        &values,
                    );
                let got = digest_of(
                    values
                        .iter()
                        .map(|v| [*v, FE::zero(), FE::zero(), FE::zero()])
                        .collect(),
                    |b, cells| {
                        let fs: Vec<Felt> = cells.iter().map(|c| Felt(c.addr())).collect();
                        emit_block_leaf(b, BlockValues::Base(&fs))
                    },
                );
                assert_eq!(got, want, "a base block of {n} values");
            }
            for n in [1usize, 2, 4, 16] {
                let values: Vec<FEE> = (0..n)
                    .map(|i| {
                        let f = felts(3, 100 + i as u64);
                        crate::tables::types::fee3([f[0], f[1], f[2]])
                    })
                    .collect();
                let want =
                    <BatchBlake3StdBackend<GoldilocksExtension> as IsMerkleTreeBackend>::hash_data(
                        &values,
                    );
                let got = digest_of(values.iter().map(ext_word).collect(), |b, cells| {
                    let es: Vec<_> = cells.iter().map(|c| c.as_ext()).collect();
                    emit_block_leaf(b, BlockValues::Ext(&es))
                });
                assert_eq!(got, want, "an extension block of {n} values");
            }
        });
    }

    /// ★ The joint leaf, resumed from the prefix's midstate, is
    /// `blake3_joint::joint_leaf` at every run width (2, 3, 4) and at the
    /// block sizes the tests and the production fold use (8, 16, 64 values),
    /// and equals the whole chain over `prefix ‖ values` from the IV.
    #[test]
    fn the_joint_leaf_from_its_midstate_is_the_hosts() {
        super::under_lean(|_lowering| {
            use crypto::merkle_tree::backends::blake3_joint::{
                JOINT_LEAF_PREFIX_LEN, joint_leaf_prefix,
            };
            for blocks in [2usize, 3, 4] {
                for per_block in [8usize, 16, 64] {
                    let values = felts(blocks * per_block, (blocks * 100 + per_block) as u64);
                    let want = joint_leaf(&values, blocks).expect("an even split");
                    let words: Vec<LfmWord> = values
                        .iter()
                        .map(|v| [*v, FE::zero(), FE::zero(), FE::zero()])
                        .collect();
                    let got = digest_of(words.clone(), |b, cells| {
                        let fs: Vec<Felt> = cells.iter().map(|c| Felt(c.addr())).collect();
                        emit_blake3_joint_leaf(b, &fs, blocks)
                    });
                    assert_eq!(got, want, "{blocks} blocks of {per_block}");
                    // The same message chained from the IV, prefix as constants.
                    let prefix = joint_leaf_prefix(blocks as u64, per_block as u64, 8);
                    let whole = digest_of(words, |b, cells| {
                        let fs: Vec<Felt> = cells.iter().map(|c| Felt(c.addr())).collect();
                        let mut t = super::super::transcript_replay::ByteString::new();
                        t.push_const(&prefix);
                        let (stream, len) = edsl::leaf_stream(b, &fs);
                        assert_eq!(len + JOINT_LEAF_PREFIX_LEN, prefix.len() + 8 * fs.len());
                        t.push_halves(&stream);
                        t.wrap_hash(b)
                    });
                    assert_eq!(whole, want, "{blocks} blocks of {per_block}, from the IV");
                }
            }
        });
    }

    /// The joint leaf binds its block count through the midstate: the same
    /// values hashed as another run width give another digest, and only the
    /// shape's own count matches the host's.
    #[test]
    fn the_joint_leaf_binds_its_block_count() {
        super::under_lean(|_lowering| {
            let values = felts(4 * 16, 7);
            let words: Vec<LfmWord> = values
                .iter()
                .map(|v| [*v, FE::zero(), FE::zero(), FE::zero()])
                .collect();
            let want = joint_leaf(&values, 4).expect("an even split");
            for blocks in [2usize, 4] {
                let got = digest_of(words.clone(), |b, cells| {
                    let fs: Vec<Felt> = cells.iter().map(|c| Felt(c.addr())).collect();
                    emit_blake3_joint_leaf(b, &fs, blocks)
                });
                assert_eq!(got == want, blocks == 4, "{blocks} blocks");
            }
        });
    }

    /// ★ The final polynomial's two values, against the host's: its encoding
    /// at a power point (`Mle::evaluate` at `ood_point(y, n)`, what
    /// `verify_final_against` compares a fold with) through the Möbius
    /// coefficients and Horner, and its value at a point (`Mle::evaluate_at`,
    /// the tail's `f(α)`), at every width the gate's chains send and wider.
    #[test]
    fn the_final_polynomials_encoding_and_value_are_the_hosts() {
        use super::super::whir_chain::{emit_mle_eval, emit_power_coefficients};
        use crate::tables::types::GoldilocksExtension;
        use multilinear::mle::Mle;
        for n in 1usize..=5 {
            let values: Vec<FEE> = (0..1u64 << n)
                .map(|i| {
                    let f = felts(3, 31 * i + n as u64);
                    crate::tables::types::fee3([f[0], f[1], f[2]])
                })
                .collect();
            let y = FE::from(0x1234_5678_9abc_u64 + n as u64);
            let point: Vec<FEE> = (0..n)
                .map(|j| {
                    let f = felts(3, 900 + j as u64);
                    crate::tables::types::fee3([f[0], f[1], f[2]])
                })
                .collect();
            let host = Mle::<GoldilocksExtension>::new(values.clone()).expect("a cube");
            let want_encoding = host
                .evaluate(&multilinear::whir_chain::ood_point(&y.to_extension(), n))
                .expect("the encoding");
            let want_value = host.evaluate(&point).expect("the value");

            let mut b = builder();
            let arena = b.declare_arena((values.len() + n + 1) as u32);
            let vs: Vec<_> = (0..values.len())
                .map(|i| b.hint_word(arena, i as u32).as_ext())
                .collect();
            let ps: Vec<_> = (0..n)
                .map(|j| b.hint_word(arena, (values.len() + j) as u32).as_ext())
                .collect();
            let yc = b.hint_felt(arena, (values.len() + n) as u32);
            let coefficients = emit_power_coefficients(&mut b, &vs, n);
            let encoding = super::super::edsl::horner_ext(&mut b, yc.as_ext(), &coefficients);
            let value = emit_mle_eval(&mut b, &vs, &ps);
            b.public(encoding.as_cell());
            b.public(value.as_cell());
            let program = compile(b.finish());
            let mut words: Vec<LfmWord> = values.iter().map(ext_word).collect();
            words.extend(point.iter().map(ext_word));
            words.push([y, FE::zero(), FE::zero(), FE::zero()]);
            let out = run_program(&program, &[words]);
            assert_eq!(
                super::super::word::word_as_ext(&out[0]),
                Some(want_encoding),
                "{n}: encoding"
            );
            assert_eq!(
                super::super::word::word_as_ext(&out[1]),
                Some(want_value),
                "{n}: value"
            );
        }
    }

    /// ★ A parent is `hash_new_parent(left, right)`: one compression of the
    /// two digests' 64 bytes, in order.
    #[test]
    fn the_parent_is_the_hosts() {
        super::under_lean(|_lowering| {
            let left: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(13) ^ 0x5A);
            let right: [u8; 32] = core::array::from_fn(|i| 0xC3 ^ (i as u8).wrapping_mul(7));
            let want =
                <BatchBlake3StdBackend<GoldilocksField> as IsMerkleTreeBackend>::hash_new_parent(
                    &left, &right,
                );
            let mut words: Vec<LfmWord> = byte_digest_words(&left).to_vec();
            words.extend(byte_digest_words(&right));
            let got = digest_of(words, |b, cells| {
                edsl::wrap_hash_pair(
                    b,
                    WrapDigest::from_pair(cells[0], cells[1]),
                    WrapDigest::from_pair(cells[2], cells[3]),
                )
            });
            assert_eq!(got, want);
        });
    }
}

// ---------------------------------------------------------------------------
// A group's stacked opening: `stacked_eval::verify` over `whir_hash`, one
// chain a run (`GroupFold::Indexed`), a tree a polynomial or one a run.
// ---------------------------------------------------------------------------

mod stacked {
    use multilinear::mle::Mle;
    use multilinear::stacked_eval::{Claimed, StackedCommitment, StackedProof};
    use multilinear::stacking::StackedLayout;
    use multilinear::whir::Domain;
    use multilinear::whir_chain::{
        CapPolicy, ChainConfig, ChainFormat, FirstFold, GrindBits, GroupFold, LeafOrder,
        Round0Trees, RoundOpenings, WhirFolds,
    };
    use multilinear::whir_commit::Commitment;

    use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

    use super::super::builder::{Cell, Ext};
    use super::super::compiler::{LfmProgram, compile};
    use super::super::edsl::WrapHash;
    use super::super::executor::execute;
    use super::super::validator::validate;
    use super::super::whir_chain::{ChainShape, RoundStorage, byte_digest_words, push_round_words};
    use super::super::whir_stacked::{
        OodWires, StackedChainWires, emit_stacked_verify_chains, emit_stacked_verify_chains_any,
    };
    use super::super::whir_transcript::WhirTranscript;
    use super::super::word::{LfmWord, ext_word, word_as_ext};
    use super::{HostTranscript, builder, hash_rows};

    type F = GoldilocksField;
    type E = GoldilocksExtension;

    #[derive(Clone)]
    pub(super) struct Case {
        heights: Vec<usize>,
        n_stack: usize,
        first: Option<usize>,
        cap: CapPolicy,
        leaves: LeafOrder,
        round0: Round0Trees,
        grind: u8,
        /// The WHIR round form at `(shrink, security bits)`, its counts
        /// sized for the bits; `None` is today's form at four queries.
        whir: Option<(usize, u8)>,
    }

    fn config(case: &Case) -> ChainConfig {
        if let Some((shrink, bits)) = case.whir {
            let mut cfg = ChainConfig::with_security_folds(
                2,
                4,
                case.first.map_or(WhirFolds::Uniform, |k| {
                    WhirFolds::First(FirstFold::new(k).expect("a tested first fold"))
                }),
                case.n_stack,
                bits,
                GrindBits::uniform(case.grind),
            );
            cfg.format.group = GroupFold::Indexed;
            cfg.format.leaves = case.leaves;
            cfg.format.round0 = case.round0;
            cfg.format.cap = case.cap;
            return cfg
                .with_whir_rounds(shrink, bits, case.n_stack)
                .expect("a tested shrink");
        }
        ChainConfig {
            log_blowup: 2,
            log_folding: 4,
            num_queries: 4,
            grind: GrindBits::uniform(case.grind),
            format: ChainFormat {
                folds: case.first.map_or(WhirFolds::Uniform, |k| {
                    WhirFolds::First(FirstFold::new(k).expect("a tested first fold"))
                }),
                group: GroupFold::Indexed,
                leaves: case.leaves,
                round0: case.round0,
                cap: case.cap,
                ..ChainFormat::DEFAULT
            },
        }
    }

    fn fee(v: u64) -> FEE {
        crate::tables::types::fee3([
            FE::from(v.wrapping_mul(6364136223846793005) >> 11),
            FE::from(v ^ 0xA5A5),
            FE::from(v.wrapping_add(7)),
        ])
    }

    pub(super) struct Fixture {
        cfg: ChainConfig,
        layout: StackedLayout,
        points: Vec<Vec<FEE>>,
        values: Vec<FEE>,
        roots: Vec<Commitment>,
        proof: StackedProof<F, E>,
        domain: Domain<F>,
        shape: ChainShape,
        /// The commit-time answers the opening carries, at `(z0, answers)`:
        /// `None` for an opening without them.
        ood: Option<(FEE, Vec<FEE>)>,
    }

    pub(super) fn build(case: &Case) -> Fixture {
        build_with(case, None)
    }

    /// [`build`], the opening carrying commit-time answers at a fixed `z0`
    /// when `answer_delta` is given: polynomial 0's answer moved by it, then
    /// stated and proved as given, so a nonzero delta is a false answer the
    /// prover's own chain carries.
    pub(super) fn build_with(case: &Case, answer_delta: Option<FEE>) -> Fixture {
        let cfg = config(case);
        let layout = StackedLayout::build(&case.heights, case.n_stack).expect("the layout packs");
        let columns: Vec<Mle<F>> = case
            .heights
            .iter()
            .enumerate()
            .map(|(c, &h)| super::chain::pseudo_mle(h, 17 + 13 * c as u64))
            .collect();
        let borrowed = multilinear::stacking::borrow(&columns);
        let points: Vec<Vec<FEE>> = case
            .heights
            .iter()
            .enumerate()
            .map(|(c, &h)| (0..h).map(|i| fee(0x5eed + (c * 37 + i) as u64)).collect())
            .collect();
        let values: Vec<FEE> = columns
            .iter()
            .zip(&points)
            .map(|(c, p)| c.evaluate_in::<E>(p).expect("a column takes its own point"))
            .collect();
        let stacked = StackedCommitment::<F>::commit(layout.clone(), &borrowed, None, &cfg)
            .expect("the group commits");
        let ood = answer_delta.map(|delta| {
            let z0 = fee(0x0bad_5eed);
            let (mut claims, _) =
                multilinear::stacked_eval::ood_claims::<F, E, _>(&layout, &borrowed, None, &z0)
                    .expect("the answers");
            claims.answers[0] += delta;
            claims
        });
        let proof = match &ood {
            None => multilinear::stacked_eval::prove::<F, E, _, _>(
                &stacked,
                &borrowed,
                None,
                &Claimed::PerColumn(&points),
                &values,
                &cfg,
                &mut HostTranscript::new(&[]),
            ),
            Some(claims) => multilinear::stacked_eval::prove_mapped_ood::<F, E, _, _>(
                &stacked,
                &borrowed,
                None,
                &Claimed::PerColumn(&points),
                &values,
                Some(claims),
                &cfg,
                &mut HostTranscript::new(&[]),
            ),
        }
        .expect("the group proves");
        let f = Fixture {
            shape: ChainShape::for_hash(&cfg, layout.n_stack(), WrapHash::Blake3),
            cfg,
            layout,
            points,
            values,
            roots: stacked.roots(),
            proof,
            domain: stacked.domain().clone(),
            ood: ood.map(|claims| (claims.z0, claims.answers)),
        };
        if answer_delta.is_none_or(|d| d == FEE::zero()) {
            assert!(host_accepts(&f, &f.proof), "the host accepts its own proof");
        }
        f
    }

    fn host_accepts(f: &Fixture, proof: &StackedProof<F, E>) -> bool {
        if let Some((z0, answers)) = &f.ood {
            return multilinear::stacked_eval::verify_ood::<F, E, _>(
                proof,
                &f.layout,
                &f.roots,
                &Claimed::PerColumn(&f.points),
                &f.values,
                Some(multilinear::stacked_eval::CommitOod { z0, answers }),
                &f.domain,
                &f.cfg,
                &mut HostTranscript::new(&[]),
            )
            .is_ok();
        }
        multilinear::stacked_eval::verify::<F, E, _>(
            proof,
            &f.layout,
            &f.roots,
            &Claimed::PerColumn(&f.points),
            &f.values,
            &f.domain,
            &f.cfg,
            &mut HostTranscript::new(&[]),
        )
        .is_ok()
    }

    /// The trees of each run: one a polynomial, or the run's one joint tree.
    fn run_trees(f: &Fixture) -> Vec<std::ops::Range<usize>> {
        let trees = multilinear::stacked_eval::round0_trees(f.layout.num_polys(), &f.cfg);
        f.shape
            .chains(f.layout.num_polys())
            .iter()
            .map(|run| {
                let first = trees
                    .iter()
                    .position(|t| t.start == run.start)
                    .expect("a tree starts the run");
                let last = trees
                    .iter()
                    .position(|t| t.end == run.end)
                    .expect("a tree ends the run");
                first..last + 1
            })
            .collect()
    }

    /// Each column's point, the values, then per run its roots (two words
    /// each), its final value and its rounds. Publishes the batching draw.
    pub(super) fn program(f: &Fixture) -> LfmProgram {
        let program = compile(emitted(f, false).finish());
        validate(&program).expect("the BLAKE3 grouped leg is admissible");
        program
    }

    /// [`program`]'s builder before it is finished: the opening through the value-blind body,
    /// or (`legacy`) through the pre-port form ([`emit_stacked_verify_chains_any`]).
    fn emitted(f: &Fixture, legacy: bool) -> super::super::builder::LfmBuilder {
        let mut b = builder();
        let runs = f.shape.chains(f.layout.num_polys());
        let trees = run_trees(f);
        let mut total: u32 =
            f.points.iter().map(|p| p.len() as u32).sum::<u32>() + f.values.len() as u32;
        let mut chain_at = Vec::new();
        for (run, t) in runs.iter().zip(&trees) {
            chain_at.push(total);
            total += 2 * t.len() as u32 + 1 + RoundStorage::words(&f.shape.run(run.len()));
        }
        // The answers' point (the stack's coordinates) and the answers, after
        // the chains.
        let ood_at = total;
        if f.ood.is_some() {
            total += (f.layout.n_stack() + f.layout.num_polys()) as u32;
        }
        let arena = b.declare_arena(total);
        let mut transcript = WhirTranscript::for_builder(&mut b);
        let mut next = 0u32;
        let points: Vec<Vec<Ext>> = f
            .points
            .iter()
            .map(|p| {
                p.iter()
                    .map(|_| {
                        let w = b.hint_word(arena, next).as_ext();
                        next += 1;
                        w
                    })
                    .collect()
            })
            .collect();
        let values: Vec<Ext> = (0..f.values.len() as u32)
            .map(|_| {
                let w = b.hint_word(arena, next).as_ext();
                next += 1;
                w
            })
            .collect();
        let mut roots: Vec<Vec<Cell>> = Vec::new();
        let mut finals: Vec<Ext> = Vec::new();
        let mut storage: Vec<RoundStorage> = Vec::new();
        for ((run, t), &base) in runs.iter().zip(&trees).zip(&chain_at) {
            let n = 2 * t.len() as u32;
            roots.push((0..n).map(|i| b.hint_word(arena, base + i)).collect());
            finals.push(b.hint_word(arena, base + n).as_ext());
            storage.push(RoundStorage::hint(
                &mut b,
                arena,
                base + n + 1,
                &f.shape.run(run.len()),
            ));
        }
        let openings: Vec<_> = storage.iter().map(RoundStorage::openings).collect();
        let rounds: Vec<Vec<_>> = storage
            .iter()
            .zip(&openings)
            .map(|(chain, (current, next))| chain.wires(current, next))
            .collect();
        let chains: Vec<StackedChainWires<'_>> = (0..runs.len())
            .map(|i| StackedChainWires {
                rounds: &rounds[i],
                roots: &roots[i],
                final_value: finals[i],
            })
            .collect();
        let claimed: Vec<&[Ext]> = points.iter().map(Vec::as_slice).collect();
        let hinted = |b: &mut super::super::builder::LfmBuilder, from: u32, n: usize| -> Vec<Ext> {
            (0..n as u32)
                .map(|i| b.hint_word(arena, from + i).as_ext())
                .collect()
        };
        let ood_wires = f.ood.as_ref().map(|_| {
            let point = hinted(&mut b, ood_at, f.layout.n_stack());
            let answers = hinted(
                &mut b,
                ood_at + f.layout.n_stack() as u32,
                f.layout.num_polys(),
            );
            (point, answers)
        });
        let ood = ood_wires
            .as_ref()
            .map(|(point, answers)| OodWires { point, answers });
        let gamma = if legacy {
            let _cs = super::super::builder::census_hook::Scope::new("emit_stacked_verify_chains");
            emit_stacked_verify_chains_any(
                &mut b,
                &mut transcript,
                &f.layout,
                &chains,
                &claimed,
                &values,
                ood,
                &f.shape,
                &f.domain,
                None,
                None,
                None,
            )
        } else {
            emit_stacked_verify_chains(
                &mut b,
                &mut transcript,
                &f.layout,
                &chains,
                &claimed,
                &values,
                ood,
                &f.shape,
                &f.domain,
            )
        };
        b.public(gamma.as_cell());
        b
    }

    /// kcsound batch 13: a native stacked opening through the value-blind body
    /// ([`kc_body::stacked::emit_stacked_chains`]) is the pre-port one instruction for
    /// instruction, scope mark for scope mark, with its chain steps at the same places: every
    /// round-form group case (one tree a polynomial or one a run, natural and coset leaves, caps,
    /// answers), under each cap lowering.
    #[test]
    fn ported_stacked_opening_matches_the_legacy_one() {
        use super::super::builder::census_hook;
        use super::super::whir_chain::onechain_steps;
        super::under_lean(|lowering| {
            for (name, case) in round_form_cases() {
                let f = build(&case);
                let run = |legacy: bool| {
                    census_hook::ON.with(|o| o.set(true));
                    census_hook::N.with(|n| n.set(0));
                    census_hook::MARKS.with(|m| m.borrow_mut().clear());
                    let (b, steps) = onechain_steps::record(|| emitted(&f, legacy));
                    census_hook::ON.with(|o| o.set(false));
                    let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                    format!("{:?} {marks:?} {steps:?}", b.instrs())
                };
                assert_eq!(run(true), run(false), "{lowering} {name}");
            }
        });
    }

    fn arena(f: &Fixture, proof: &StackedProof<F, E>) -> Vec<LfmWord> {
        let mut words: Vec<LfmWord> = f.points.iter().flatten().map(ext_word).collect();
        words.extend(f.values.iter().map(ext_word));
        let runs = f.shape.chains(f.layout.num_polys());
        for ((chain, run), t) in proof.polys.iter().zip(&runs).zip(run_trees(f)) {
            for root in &f.roots[t] {
                words.extend(byte_digest_words(root));
            }
            words.push(ext_word(&chain.final_value));
            push_round_words(&mut words, &f.shape.run(run.len()), chain);
        }
        if let Some((z0, answers)) = &f.ood {
            let point = multilinear::whir_chain::ood_point(z0, f.layout.n_stack());
            words.extend(point.iter().map(ext_word));
            words.extend(answers.iter().map(ext_word));
        }
        words
    }

    fn runs(program: &LfmProgram, words: Vec<LfmWord>) -> Result<FEE, String> {
        let exec = execute(program, &[words]).map_err(|e| format!("{e:?}"))?;
        word_as_ext(&exec.public_words[0].1).ok_or_else(|| "no published draw".to_string())
    }

    /// The host's batching draw: the stacked verifier's first sample after
    /// absorbing the claimed values, replayed on the host transcript.
    fn host_gamma(f: &Fixture) -> FEE {
        use crypto::fiat_shamir::is_transcript::IsTranscript;
        let mut t = HostTranscript::new(&[]);
        for v in &f.values {
            t.append_field_element(v);
        }
        t.sample_field_element()
    }

    pub(super) fn cases() -> Vec<(&'static str, Case)> {
        let base = |heights: &[usize], n_stack| Case {
            heights: heights.to_vec(),
            n_stack,
            first: Some(6),
            cap: CapPolicy::Off,
            leaves: LeafOrder::Natural,
            round0: Round0Trees::Each,
            grind: 4,
            whir: None,
        };
        let mut cases = Vec::new();
        for round0 in [Round0Trees::Each, Round0Trees::One] {
            for leaves in [LeafOrder::Natural, LeafOrder::Coset] {
                for cap in [CapPolicy::Off, CapPolicy::Fixed(2), CapPolicy::Auto] {
                    cases.push((
                        "three polys",
                        Case {
                            round0,
                            leaves,
                            cap,
                            ..base(&[9; 3], 9)
                        },
                    ));
                }
                cases.push((
                    "two polys",
                    Case {
                        round0,
                        leaves,
                        ..base(&[9; 2], 9)
                    },
                ));
                cases.push((
                    "four polys",
                    Case {
                        round0,
                        leaves,
                        ..base(&[9; 4], 9)
                    },
                ));
                cases.push((
                    "five polys split [4, 1]",
                    Case {
                        round0,
                        leaves,
                        ..base(&[8; 5], 8)
                    },
                ));
                cases.push((
                    "mixed heights",
                    Case {
                        round0,
                        leaves,
                        ..base(&[8, 5, 8, 3, 7, 8], 8)
                    },
                ));
            }
        }
        cases
    }

    /// The group openings the round-form gates run: every case above under
    /// the round form at shrink 3 (and the three-polynomial runs at shrink 2),
    /// their counts sized for 20 bits.
    fn round_form_cases() -> Vec<(&'static str, Case)> {
        let mut out = Vec::new();
        for (name, case) in cases() {
            if name == "three polys" && case.cap == CapPolicy::Off {
                out.push((
                    "three polys, shrink 2",
                    Case {
                        whir: Some((2, 20)),
                        ..case.clone()
                    },
                ));
            }
            out.push((
                name,
                Case {
                    whir: Some((3, 20)),
                    ..case
                },
            ));
        }
        out
    }

    /// ★ THE ROUND-FORM GROUPED GATE. Under the round form — round 0 one tree
    /// a polynomial or one a run, its every tree (or its joint leaf) opened at
    /// each drawn position and the blocks combined and folded into a claim on
    /// the successor — the emitted leg executes on every proof the host
    /// accepts, under both lowerings; its batching draw is the host's; and it
    /// hashes with BLAKE3 alone, fewer compressions than today's form.
    #[test]
    fn a_round_form_blake3_group_opening_executes_on_proofs_the_host_accepts() {
        super::under_lean(|lowering| {
            for (name, case) in round_form_cases() {
                let f = build(&case);
                let program = program(&f);
                let (blake3, other) = hash_rows(&program);
                assert_eq!(other, 0, "{name}: BLAKE3 alone");
                let gamma = runs(&program, arena(&f, &f.proof)).unwrap_or_else(|e| {
                    panic!(
                        "{lowering} {name} ({:?}, {:?}, {:?}): refused an accepted proof: {e}",
                        case.round0, case.leaves, case.cap
                    )
                });
                assert_eq!(gamma, host_gamma(&f), "{name}: the batching draw");
                println!(
                    "ROUND FORM GROUP {lowering} {name} ({:?}, {:?}, {:?}): queries {:?} · {blake3} \
                     compressions",
                    case.round0, case.leaves, case.cap, f.shape.round_queries
                );
            }
        });
    }

    /// ★ THE ROUND-FORM JOINT TAMPER ARM. One tree a run, natural and coset:
    /// a value off in a joint leaf's block, a joint path node, a later round's
    /// opened value, and an out-of-domain value are refused by the host and
    /// have no execution; a successor block at round 0 is refused by the
    /// arena too.
    #[test]
    fn a_tampered_round_form_joint_blake3_leg_cannot_execute() {
        super::under_lean(|lowering| {
            for leaves in [LeafOrder::Natural, LeafOrder::Coset] {
                let case = Case {
                    heights: vec![9; 3],
                    n_stack: 9,
                    first: Some(6),
                    cap: CapPolicy::Fixed(2),
                    leaves,
                    round0: Round0Trees::One,
                    grind: 0,
                    whir: Some((3, 20)),
                };
                let f = build(&case);
                let program = program(&f);
                runs(&program, arena(&f, &f.proof)).expect("the control executes");
                let mut forgeries = Vec::new();
                for t in [0usize, 64 + 5] {
                    let mut forged = f.proof.clone();
                    match &mut forged.polys[0].rounds[0].openings {
                        RoundOpenings::BaseJoint(p) => p.current[1].values[t] += FE::one(),
                        _ => panic!("chain 0 is joint"),
                    }
                    forgeries.push((format!("value {t}"), forged));
                }
                let mut node = f.proof.clone();
                match &mut node.polys[0].rounds[0].openings {
                    RoundOpenings::BaseJoint(p) => p.current[2].proof.merkle_path[0][31] ^= 1,
                    _ => panic!("chain 0 is joint"),
                }
                forgeries.push(("a path node".to_string(), node));
                let mut later = f.proof.clone();
                match &mut later.polys[0].rounds[1].openings {
                    RoundOpenings::Extension(p) => p.current[0].values[1] += FEE::one(),
                    _ => panic!("round 1 is extension-valued"),
                }
                forgeries.push(("round 1's opened value".to_string(), later));
                let mut ood = f.proof.clone();
                if let Some(v) = ood.polys[0].rounds[0].ood_value.as_mut() {
                    *v += FEE::one();
                }
                forgeries.push(("round 0's out-of-domain value".to_string(), ood));
                let mut successor = f.proof.clone();
                let block = match &successor.polys[0].rounds[1].openings {
                    RoundOpenings::Extension(p) => p.current[0].clone(),
                    _ => panic!("round 1 is extension-valued"),
                };
                match &mut successor.polys[0].rounds[0].openings {
                    RoundOpenings::BaseJoint(p) => p.next.push(block),
                    _ => panic!("chain 0 is joint"),
                }
                let mut words = Vec::new();
                assert!(
                    super::super::whir_chain::try_push_round_words(
                        &mut words,
                        &f.shape.run(3),
                        &successor.polys[0]
                    )
                    .is_err(),
                    "a successor block: the arena refuses it"
                );
                forgeries.push(("a successor block at round 0".to_string(), successor));
                for (what, forged) in &forgeries {
                    assert!(!host_accepts(&f, forged), "{what} ({leaves:?}): host");
                    assert!(
                        runs(&program, arena(&f, forged)).is_err(),
                        "{lowering} {what} ({leaves:?}): must have no execution"
                    );
                }
            }
        });
    }
}

/// The production chain's compressions under BLAKE3, by closed form (the cost
/// model the chain gates hold to the emission): a run of `P'` stacked
/// polynomials of the default stack, one tree a run (joint leaves) and one a
/// polynomial. Prints, asserts only the forms' internal consistency.
#[test]
fn the_production_blake3_run_costs_its_closed_form() {
    use super::whir_chain::{
        ChainShape, chain_cap_perms, chain_grind_perms, chain_opening_perms, chain_perms,
    };
    use super::whir_transcript::SpongeEntry;
    use crate::zf_format::ZfFormat;
    use multilinear::whir_chain::{GroupFold, Round0Trees};
    let zf = ZfFormat::DEFAULT;
    let n = zf.whir_stack.get();
    let mut config = crate::multilinear_prove::chain_config_under(&zf, &[(3, n)]);
    config.format.group = GroupFold::Indexed;
    config.format.leaves = zf.whir_leaves;
    for trees in [Round0Trees::One, Round0Trees::Each] {
        config.format.round0 = trees;
        for run in [1usize, 2, 3] {
            let b3 = ChainShape::for_hash(&config, n, WrapHash::Blake3).run(run);
            let b3_total = chain_perms(&b3, SpongeEntry::fresh_for(WrapHash::Blake3));
            assert!(chain_opening_perms(&b3) <= b3_total);
            println!(
                "PRODUCTION RUN {trees:?} x{run}: stack 2^{n} · schedule {:?} · Q {} · caps {:?} · \
                 BLAKE3 compressions {b3_total} (openings {} incl. caps {}, grinds {})",
                b3.schedule,
                b3.num_queries,
                b3.caps,
                chain_opening_perms(&b3),
                chain_cap_perms(&b3),
                chain_grind_perms(&b3),
            );
        }
    }
}

/// ★ What the packed compare admits, exactly. A height-2 cap of four nodes is
/// authenticated against its host root; an opening at the cap's own level
/// (no walk) compares a hinted digest with node `idx`. Packed, the node
/// itself executes, every single-lane change of it is refused, and the
/// node's documented partner — a `(lo = a, hi = 0)` pair replaced by
/// `(lo = a + 1, hi = 2^32 − 1)`, the one non-injective case of
/// `lo + 2^32·hi mod p` — executes too (the at most 16 packed-equal
/// digests). Plain, the partner is refused.
#[test]
fn the_packed_cap_compare_admits_the_node_and_its_partners_only() {
    use super::merkle_cap::CapCells;
    use super::word::base_word;
    use crate::tables::types::GoldilocksField;
    use crypto::merkle_tree::backends::types::BatchBlake3StdBackend;
    use crypto::merkle_tree::traits::IsMerkleTreeBackend;
    type Std = BatchBlake3StdBackend<GoldilocksField>;
    let mut nodes: Vec<[u8; 32]> = (0..4u8)
        .map(|n| core::array::from_fn(|i| (i as u8).wrapping_mul(29) ^ n.wrapping_mul(0x47) ^ 0x3C))
        .collect();
    // Node 2's first lane pair (lanes 0 and 1: lo, hi) is (a, 0): a partner exists.
    nodes[2][0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    nodes[2][4..8].copy_from_slice(&0u32.to_le_bytes());
    let l = Std::hash_new_parent(&nodes[0], &nodes[1]);
    let r = Std::hash_new_parent(&nodes[2], &nodes[3]);
    let root = Std::hash_new_parent(&l, &r);
    use super::merkle_cap::{CAP_MUX_OVERRIDE, CapMux};
    let run = |mode: CapMux, idx: u64, leaf: [u8; 32]| -> bool {
        let mut b = builder();
        // Words: four nodes, the leaf, the root (two words each), the index.
        let arena = b.declare_arena(13);
        let digest = |b: &mut LfmBuilder, at: u32| {
            WrapDigest::from_pair(b.hint_word(arena, at), b.hint_word(arena, at + 1))
        };
        let cap: Vec<WrapDigest> = (0..4).map(|n| digest(&mut b, 2 * n)).collect();
        let leaf_d = digest(&mut b, 8);
        let root_d = digest(&mut b, 10);
        let root_lanes = [b.unpack(root_d[0]), b.unpack(root_d[1])];
        CAP_MUX_OVERRIDE.with(|c| c.set(Some(mode)));
        let cells = CapCells::authenticate(&mut b, &cap, &root_lanes);
        let index = b.hint_felt(arena, 12);
        let bits = b.bit_dec(index, 2);
        cells.verify_path(&mut b, leaf_d, &bits, &[]);
        CAP_MUX_OVERRIDE.with(|c| c.set(None));
        let program = compile(b.finish());
        validate(&program).expect("admissible");
        let mut words: Vec<LfmWord> = Vec::new();
        for node in &nodes {
            words.extend(digest_words(node));
        }
        words.extend(digest_words(&leaf));
        words.extend(digest_words(&root));
        words.push(base_word(FE::from(idx)));
        execute(&program, &[words]).is_ok()
    };
    under_lean(|_lowering| {
        for packed in [CapMux::Plain, CapMux::Packed, CapMux::Indexed] {
            for idx in 0..4u64 {
                assert!(
                    run(packed, idx, nodes[idx as usize]),
                    "{packed:?}: node {idx} itself"
                );
                for lane in 0..8 {
                    let mut off = nodes[idx as usize];
                    off[4 * lane] ^= 0x01;
                    assert!(
                        !run(packed, idx, off),
                        "{packed:?}: node {idx} with lane {lane} off"
                    );
                }
            }
            assert!(
                !run(packed, 1, nodes[2]),
                "{packed:?}: another node's digest"
            );
            // Node 2's partner: lane pair 0 from (a, 0) to (a + 1, 2^32 − 1).
            let mut partner = nodes[2];
            partner[0..4].copy_from_slice(&0x1234_5679u32.to_le_bytes());
            partner[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(
                run(packed, 2, partner),
                packed != CapMux::Plain,
                "the partner digest passes the packed compare only ({packed:?})"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Today's chain programs, pinned across the round form's arrival.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The WHIR round form's in-guest verifier, against the host.
// ---------------------------------------------------------------------------

pub(crate) mod round_form;

// ---------------------------------------------------------------------------
// Route-2 piece 8c′: one routed word (D-ROUTE2-PIECE8-astra, "Repricing after 8b").
// ---------------------------------------------------------------------------

/// The routed payloads: eight extension values, installed once (hinted words, the nodes of one cap
/// table), each read back through one `CAP_READ` at its index and consumed twice from that one read:
/// absorbed at the hash site (`absorb_ext`) and folded into a Horner accumulator under a challenge.
const ROUTED: usize = 8;

fn routed_values() -> Vec<FEE> {
    routed_values_n(ROUTED)
}

fn routed_values_n(n: usize) -> Vec<FEE> {
    (0..n as u64).map(|i| ext_from(0x8C00 + 17 * i)).collect()
}

/// The host: `lead`, r0, the eight values in `order`, the accumulator Σ under r0 (Horner), r1, state.
fn routed_host(values: &[FEE]) -> (FEE, FEE, [u8; 32]) {
    let mut host = HostTranscript::new(&[]);
    host.append_bytes(b"route");
    let r0 = host.sample_field_element();
    let mut acc = FEE::zero();
    for v in values {
        host.append_field_element(v);
        acc = &acc * &r0 + v;
    }
    host.append_field_element(&acc);
    let r1 = host.sample_field_element();
    (r0, r1, host.state())
}

/// The program: `order[k]` is the index the k-th read takes; a constant index (`cap_read_at`) or one
/// from its bits (`cap_read`). With `routed = false`, the same transcript and arithmetic straight from
/// the hinted words (today's path), for the row count.
fn routed_program(order: &[usize], routed: bool, from_bits: bool) -> LfmProgram {
    routed_program_n(ROUTED, order, routed, from_bits)
}

/// [`routed_program`] over `n` installed payloads.
fn routed_program_n(n: usize, order: &[usize], routed: bool, from_bits: bool) -> LfmProgram {
    let mut b = builder();
    let arena = b.declare_arena(n as u32);
    let words: Vec<_> = (0..n as u32).map(|i| b.hint_word(arena, i)).collect();
    // The transcript's compressions are lean rows, so the cap tables have their lean tables.
    let handle = routed.then(|| b.cap_table(&words));
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"route");
    let r0 = t.sample_ext(&mut b);
    let mut acc = b.ext_const(&FEE::zero());
    for &k in order {
        let x = match handle {
            Some(h) if from_bits => {
                let i = b.felt_const(FE::from(k as u64));
                let bits = b.bit_dec(i, ROUTED.trailing_zeros() as usize);
                b.cap_read(h, &bits).as_ext()
            }
            Some(h) => {
                let i = b.felt_const(FE::from(k as u64));
                b.cap_read_at(h, i).as_ext()
            }
            None => words[k].as_ext(),
        };
        t.absorb_ext(&mut b, x);
        acc = b.emul_add(acc, r0, x);
    }
    t.absorb_ext(&mut b, acc);
    let r1 = t.sample_ext(&mut b);
    let state = t.state_digest(&mut b);
    b.public(r0.as_cell());
    b.public(r1.as_cell());
    publish_digest(&mut b, state);
    compile(b.finish())
}

fn routed_rows(program: &LfmProgram) -> [usize; super::compiler::NUM_CHIPS] {
    let mut rows = [0usize; super::compiler::NUM_CHIPS];
    for instr in &program.instrs {
        let (c, n) = super::compiler::chip_rows_of(instr);
        rows[c] += n;
    }
    rows
}

/// ★ 8c′: a routed word read once through `CAP_READ` feeds both the hash and the arithmetic, and the
/// machine's challenges and outgoing state are the host's. Refused: a nonzero fourth lane (the ext
/// receive), a changed lane value (moves the challenge), a changed index (moves the challenge; past the
/// table, no execution), and a changed multiplicity (the admission validator). Prints the rows the
/// routing adds by chip, against the same transcript read straight from the hinted words.
#[test]
fn route2_piece8c_one_routed_word() {
    under_lean(|_| {
        let values = routed_values();
        let arena: Vec<LfmWord> = values.iter().map(ext_word).collect();
        let order: Vec<usize> = (0..ROUTED).collect();
        let (h0, h1, hstate) = routed_host(&values);
        for from_bits in [false, true] {
            let program = routed_program(&order, true, from_bits);
            validate(&program).expect("admissible");
            let words = run_program(&program, std::slice::from_ref(&arena));
            assert_eq!(word_as_ext(&words[0]), Some(h0), "r0");
            assert_eq!(
                word_as_ext(&words[1]),
                Some(h1),
                "r1 after the routed absorbs"
            );
            assert_eq!(digest_bytes(&words[2..4]), hstate, "the outgoing state");

            // A nonzero fourth lane on one routed word: the ext receive refuses it.
            let mut lane3 = arena.clone();
            lane3[3][3] = FE::one();
            let refusal = execute(&program, &[lane3]).expect_err("a fourth lane must not execute");
            println!("R2P8C lane 3 refused: {refusal:?}");
            // A changed coordinate: executes, and the challenge is no longer the host's.
            let mut lane0 = arena.clone();
            lane0[3][1] += FE::one();
            let moved = run_program(&program, &[lane0]);
            assert_ne!(word_as_ext(&moved[1]), Some(h1), "a changed lane moves r1");

            // A changed index (slot 3 reads node 5): the challenge moves.
            let mut swapped = order.clone();
            swapped[3] = 5;
            let p = routed_program(&swapped, true, from_bits);
            let w = run_program(&p, std::slice::from_ref(&arena));
            assert_ne!(word_as_ext(&w[1]), Some(h1), "a changed index moves r1");

            // A changed multiplicity on the read: the validator refuses it.
            let mut forged = routed_program(&order, true, from_bits);
            let read = forged
                .instrs
                .iter_mut()
                .find_map(|i| match i {
                    Instr::CapRead { mult, .. } => Some(mult),
                    _ => None,
                })
                .expect("a cap read");
            *read += 1;
            assert!(validate(&forged).is_err(), "a changed read multiplicity");
            let mut forged = routed_program(&order, true, from_bits);
            let node = forged
                .instrs
                .iter_mut()
                .find_map(|i| match i {
                    Instr::CapTable(t) => Some(&mut t.handle_mult),
                    _ => None,
                })
                .expect("a cap table");
            *node += 1;
            assert!(validate(&forged).is_err(), "a changed handle multiplicity");
        }
        // An index past the table has no execution.
        let mut past = super::builder::LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = past.declare_arena(2);
        let nodes = [past.hint_word(a, 0), past.hint_word(a, 1)];
        let h = past.cap_table(&nodes);
        let i = past.felt_const(FE::from(2u64));
        let out = past.cap_read_at(h, i);
        let mut t = WhirTranscript::for_builder(&mut past);
        t.absorb_ext(&mut past, out.as_ext());
        let r = t.sample_ext(&mut past);
        past.public(r.as_cell());
        let past = compile(past.finish());
        assert!(
            execute(&past, &[arena[..2].to_vec()]).is_err(),
            "a read past the table"
        );

        // Rows: routed (constant index, index from bits) vs the hinted words read directly.
        let names = [
            "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
            "CAP", "CAP_READ",
        ];
        let direct = routed_rows(&routed_program(&order, false, false));
        for (tag, from_bits) in [("const index", false), ("index from bits", true)] {
            let routed = routed_rows(&routed_program(&order, true, from_bits));
            let delta: Vec<(&str, i64)> = names
                .iter()
                .zip(routed.iter().zip(&direct))
                .map(|(n, (r, d))| (*n, *r as i64 - *d as i64))
                .filter(|(_, d)| *d != 0)
                .collect();
            println!(
                "R2P8C rows {tag}: routed {routed:?} direct {direct:?} | added for {ROUTED} payloads {delta:?}"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Route-2 piece 8d′: two physical layouts, one outer key.
// ---------------------------------------------------------------------------

type Rows = [usize; super::compiler::NUM_CHIPS];

/// One authorized physical profile of the tuple: its pinned capacity (rows a family) and the
/// per-family cuts its layout is built with.
struct Profile {
    cap: Rows,
    cuts: [Option<u32>; super::compiler::NUM_CHIPS],
}

/// A profile's layout, built from source by the production shape builder: every family at its
/// capacity (`ProgramRows::real` = the capacity, so the padded heights are the capacity's), bound to
/// `bound`. Returns the artifacts and the W-LFM program ID.
fn profile_layout(
    p: &Profile,
    bound: [u8; 32],
) -> (
    super::wlfm::WlfmArtifacts,
    multilinear::whir_commit::Commitment,
) {
    let width = super::compiler::emit_rows(&[], 0, 0)
        .into_array()
        .map(|g| g.width);
    let rows = super::wlfm::ProgramRows {
        real: p.cap,
        width,
        greedy_lean_tail: false,
        lean_tail: super::levels::level_lean_tail(1),
    };
    let _cuts = super::wlfm::test_format::set_chip_cuts(p.cuts);
    let build = super::levels::build_level_shape(
        &rows,
        None,
        (super::levels::LevelStop::DEFAULT, 1),
        super::levels::DEFAULT_BLOCK_LAST,
        Some(bound),
    )
    .expect("profile layout");
    let id = super::wlfm::wlfm_program_id(&build.artifacts);
    (build.artifacts, id)
}

/// A catalog leaf: tuple, profile index, capacity, program ID, closing root.
fn catalog_leaf(profile: u8, cap: &Rows, id: &[u8; 32], closing: &[u8; 32]) -> [u8; 32] {
    use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
    use digest::Digest;
    let mut h = Keccak256::new();
    h.update(b"route2-8d-tuple");
    h.update([profile]);
    for c in cap {
        h.update((*c as u64).to_le_bytes());
    }
    h.update(id);
    h.update(closing);
    h.finalize().into()
}

fn node(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
    use digest::Digest;
    let mut h = Keccak256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}

/// The closing root a parent opens for a profile's child: here the layout's identity and its table
/// heights (a fixture stand-in for the prepared/closing roots the real leaf binds).
fn closing_of(a: &super::wlfm::WlfmArtifacts) -> [u8; 32] {
    use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
    use digest::Digest;
    let mut h = Keccak256::new();
    h.update(b"route2-8d-closing");
    h.update(&a.table_num_vars);
    for chunks in &a.lfm_chunks {
        h.update((chunks.len() as u64).to_le_bytes());
    }
    h.finalize().into()
}

/// What a proof presents to the outer verifier: the profile it claims, that profile's leaf fields,
/// the sibling to the root, and the layout it was proved under.
#[derive(Clone)]
struct Presented {
    profile: u8,
    cap: Rows,
    id: [u8; 32],
    closing: [u8; 32],
    sibling: [u8; 32],
    layout: super::wlfm::WlfmArtifacts,
}

/// The outer verifier. The capacities are verifier-side constants (`pinned`), never read from the
/// proof: it selects the profile from the statement's required rows `u` (normal iff it fits, else
/// overflow iff it fits, else refused), checks the presented profile is that one, its leaf is under
/// the one root, the layout's own identity is the leaf's, and every family's tables cover `u`.
fn outer_verify(
    root: &[u8; 32],
    pinned: &[Rows; 2],
    u: &Rows,
    p: &Presented,
) -> Result<(), String> {
    let fits = |cap: &Rows| u.iter().zip(cap).all(|(r, c)| r <= c);
    let selected = if fits(&pinned[0]) {
        0u8
    } else if fits(&pinned[1]) {
        1
    } else {
        return Err("no authorized profile holds the statement".into());
    };
    if p.profile != selected {
        return Err(format!(
            "profile {} presented, {selected} selected",
            p.profile
        ));
    }
    if p.cap != pinned[selected as usize] {
        return Err("capacity is not the pinned one".into());
    }
    let leaf = catalog_leaf(p.profile, &p.cap, &p.id, &p.closing);
    let up = if p.profile == 0 {
        node(&leaf, &p.sibling)
    } else {
        node(&p.sibling, &leaf)
    };
    if &up != root {
        return Err("leaf not under the outer root".into());
    }
    if super::wlfm::wlfm_program_id(&p.layout) != p.id {
        return Err("the proof's layout is not the leaf's program".into());
    }
    if closing_of(&p.layout) != p.closing {
        return Err("closing root mismatch".into());
    }
    // Coverage: each LFM family's tables hold its required rows (a missing tail cannot).
    let lfm = [
        super::compiler::chip::CONST,
        super::compiler::chip::BALU,
        super::compiler::chip::XALU,
        super::compiler::chip::SELECT,
        super::compiler::chip::BITDEC,
        super::compiler::chip::LANES,
        super::compiler::chip::HINT,
        super::compiler::chip::PUBLIC,
    ];
    for (i, &c) in lfm.iter().enumerate() {
        let held: usize = p.layout.lfm_chunks.get(i).map_or(0, |ch| ch.iter().sum());
        if held < u[c] {
            return Err(format!("family {c}: {held} rows held, {} required", u[c]));
        }
    }
    Ok(())
}

fn live_rows(n: usize) -> (LfmProgram, Rows) {
    let order: Vec<usize> = (0..n).collect();
    let program = routed_program_n(n, &order, true, false);
    let rows = super::wlfm::ProgramRows::of(&program).real;
    (program, rows)
}

/// ★ 8d′: a tiny normal/overflow pair from source under one outer root. The tuple routine is 8c′'s
/// routed program; the normal profile's capacity is its rows at 8 payloads, the overflow's at 16
/// (LANES cut at 2^6 there, so it has a tail table). Exact fit and one row over select normal and
/// overflow; overflow by one is refused. Both legitimate selections verify; a wrong profile, a
/// swapped closing root, a missing tail and a padded write fail.
#[test]
fn route2_piece8d_two_layouts_one_outer_key() {
    use super::compiler::{NUM_CHIPS, chip};
    under_lean(|_| {
        let (_, cap_n) = live_rows(ROUTED);
        let (_, cap_o) = live_rows(2 * ROUTED);
        let mut cuts_o = [None; NUM_CHIPS];
        cuts_o[chip::LANES] = Some(6);
        let normal = Profile {
            cap: cap_n,
            cuts: [None; NUM_CHIPS],
        };
        let overflow = Profile {
            cap: cap_o,
            cuts: cuts_o,
        };
        let bound = [0x8D; 32];
        let (art_n, id_n) = profile_layout(&normal, bound);
        let (art_o, id_o) = profile_layout(&overflow, bound);
        assert_ne!(id_n, id_o, "two physical profiles, two program IDs");
        println!(
            "R2P8D normal cap {cap_n:?} chunks {:?} | overflow cap {cap_o:?} chunks {:?}",
            art_n.lfm_chunks, art_o.lfm_chunks
        );
        let (cl_n, cl_o) = (closing_of(&art_n), closing_of(&art_o));
        let leaf_n = catalog_leaf(0, &cap_n, &id_n, &cl_n);
        let leaf_o = catalog_leaf(1, &cap_o, &id_o, &cl_o);
        let root = node(&leaf_n, &leaf_o);
        let pinned = [cap_n, cap_o];
        let present_n = Presented {
            profile: 0,
            cap: cap_n,
            id: id_n,
            closing: cl_n,
            sibling: leaf_o,
            layout: art_n.clone(),
        };
        let present_o = Presented {
            profile: 1,
            cap: cap_o,
            id: id_o,
            closing: cl_o,
            sibling: leaf_n,
            layout: art_o.clone(),
        };

        // Exact fit: the 8-payload statement takes normal; its program executes and matches the host.
        let (prog8, u8_) = live_rows(ROUTED);
        assert_eq!(u8_, cap_n, "exact fit");
        outer_verify(&root, &pinned, &u8_, &present_n).expect("normal verifies");
        assert!(
            outer_verify(&root, &pinned, &u8_, &present_o).is_err(),
            "wrong profile: overflow presented where normal is selected"
        );
        let vals = routed_values_n(ROUTED);
        let words = run_program(&prog8, &[vals.iter().map(ext_word).collect()]);
        let (_, h1, _) = routed_host(&vals);
        assert_eq!(word_as_ext(&words[1]), Some(h1));

        // One row over (synthetic: one XALU row past normal's capacity): overflow.
        let mut one_over = cap_n;
        one_over[chip::XALU] += 1;
        assert!(
            outer_verify(&root, &pinned, &one_over, &present_n).is_err(),
            "one row over normal"
        );
        outer_verify(&root, &pinned, &one_over, &present_o).expect("one row over takes overflow");
        // A real statement past normal: 9 payloads.
        let (prog9, u9) = live_rows(ROUTED + 1);
        assert!(outer_verify(&root, &pinned, &u9, &present_n).is_err());
        outer_verify(&root, &pinned, &u9, &present_o).expect("9 payloads verify under overflow");
        let vals9 = routed_values_n(ROUTED + 1);
        let words = run_program(&prog9, &[vals9.iter().map(ext_word).collect()]);
        assert_eq!(word_as_ext(&words[1]), Some(routed_host(&vals9).1));
        // Exact overflow fit, then overflow by one: refused by both.
        let (_, u16_) = live_rows(2 * ROUTED);
        outer_verify(&root, &pinned, &u16_, &present_o).expect("exact overflow fit");
        let mut over = cap_o;
        over[chip::XALU] += 1;
        assert!(
            outer_verify(&root, &pinned, &over, &present_o).is_err(),
            "overflow by one"
        );
        assert!(outer_verify(&root, &pinned, &over, &present_n).is_err());
        let (_, u17) = live_rows(2 * ROUTED + 1);
        assert!(
            outer_verify(&root, &pinned, &u17, &present_o).is_err(),
            "17 payloads"
        );

        // Swapped closing roots.
        let mut swapped = present_n.clone();
        swapped.closing = cl_o;
        assert!(
            outer_verify(&root, &pinned, &u8_, &swapped).is_err(),
            "swapped closing root"
        );
        // A proof made under the other layout but presenting normal's leaf.
        let mut other = present_n.clone();
        other.layout = art_o.clone();
        assert!(
            outer_verify(&root, &pinned, &u8_, &other).is_err(),
            "layout not the leaf's"
        );
        // A missing tail: overflow's LANES without its tail table.
        let mut tailless = present_o.clone();
        let lanes = 5; // LANES' place among the LFM chips' chunk lists
        assert!(
            tailless.layout.lfm_chunks[lanes].len() > 1,
            "overflow's LANES has a tail"
        );
        tailless.layout.lfm_chunks[lanes].pop();
        let tables_before: usize = tailless.layout.lfm_chunks[..lanes]
            .iter()
            .map(Vec::len)
            .sum();
        let at = tables_before + tailless.layout.lfm_chunks[lanes].len();
        tailless.layout.table_num_vars.remove(at);
        tailless.layout.counts.remove(at);
        let refusal = outer_verify(&root, &pinned, &u16_, &tailless).expect_err("missing tail");
        println!("R2P8D missing tail refused: {refusal}");
        // Even with the leaf's own ID and closing root re-attached, coverage refuses it.
        let mut covered = tailless.clone();
        covered.id = super::wlfm::wlfm_program_id(&covered.layout);
        covered.closing = closing_of(&covered.layout);
        assert!(outer_verify(&root, &pinned, &u16_, &covered).is_err());

        // A padded write: a multiplicity in the first padding row of the live program's BALU group
        // (72 rows, padded to 128).
        let mut dirty = live_rows(ROUTED).0;
        validate(&dirty).expect("the honest program is admissible");
        let row = dirty.groups.balu.real_rows;
        dirty
            .groups
            .balu
            .set(row, super::layout::balu::MULT, FE::one());
        let refusal = validate(&dirty).expect_err("a padded write");
        println!("R2P8D padded write refused: {refusal:?}");
    });
}

// ---------------------------------------------------------------------------
// Route-2 piece 8e′, slice E1: one counted routine (D-ROUTE2-PIECE8-astra, P0-COVERS).
// ---------------------------------------------------------------------------

/// The counted routine's capacity in rounds (the profile's slots) and the bits of its counter.
const E1_CAP: usize = 6;
const E1_BITS: usize = 3;
/// A degree-3 round sends three evaluations (`g(0)` is recovered).
const E1_DEG: usize = 3;

/// How the program obtains its per-slot active bits.
#[derive(Clone, Copy, PartialEq, Debug)]
enum E1Mode {
    /// Derived from the counter `m` (the design): `a_j = [m > j]`, `m` range-checked and published.
    Derived,
    /// MUTANT: the active bits are free hinted cells (booleans), not tied to `m`.
    FreeBits,
    /// MUTANT: bits derived from `m`, but `m` is not published (the end counter is the prover's).
    Unpublished,
    /// Rows baseline: every slot live, the production rounds straight on the transcript (no counter,
    /// no MUX).
    Straight,
    /// Derived and published, and `m` asserted equal to this verifier-derived count in the program
    /// (`route2_counts::emit_count_is`: the verifier-constant form of review M-R2.1).
    Checked(u64),
}

/// Arena: `[claim0, m, slot_0 (3 evaluations), …, slot_{CAP−1}, free bits (CAP)]`.
fn e1_arena(claim0: &FEE, m: u64, slots: &[[FEE; E1_DEG]], bits: &[u64]) -> Vec<LfmWord> {
    let mut a = vec![ext_word(claim0), super::word::base_word(FE::from(m))];
    for s in slots {
        a.extend(s.iter().map(ext_word));
    }
    a.extend(bits.iter().map(|&x| super::word::base_word(FE::from(x))));
    a
}

fn e1_slots(seed: u64) -> Vec<[FEE; E1_DEG]> {
    (0..E1_CAP as u64)
        .map(|j| std::array::from_fn(|k| ext_from(seed + 31 * j + k as u64)))
        .collect()
}

/// `active[j] = [m > j]` for `j < cap`, and `[m > cap]` asserted zero, over a counter range-checked
/// to `bits` bits: `x_j = m + 2^bits − 1 − j < 2^(bits+1)`, whose bit `bits` is `[m ≥ j + 1]`.
fn e1_active_bits(b: &mut LfmBuilder, m: Felt, cap: usize, bits: usize) -> Vec<Bit> {
    // Range: m = Σ bit_i 2^i over its low `bits` bits.
    let low = b.bit_dec(m, bits);
    let mut acc = b.felt_const(FE::zero());
    for (i, bit) in low.iter().enumerate() {
        let w = b.felt_const(FE::from(1u64 << i));
        acc = b.mul_add(bit.as_felt(), w, acc);
    }
    b.assert_eq(acc, m);
    let mut active = Vec::with_capacity(cap);
    for j in 0..=cap {
        let shift = b.felt_const(FE::from((1u64 << bits) - 1 - j as u64));
        let x = b.add(m, shift);
        let a = b.bit_dec(x, bits + 1)[bits];
        if j < cap {
            active.push(a);
        } else {
            let zero = b.felt_const(FE::zero());
            b.assert_eq(a.as_felt(), zero);
        }
    }
    active
}

/// The counted routine: `slots.len()` degree-3 round slots, slot `j` live iff `active[j]`. A live
/// slot is the production round (absorb its evaluations, draw `r`, `emit_sumcheck_round`); its
/// outgoing sponge halves and claim replace the carried ones through one MUX each. A dead slot
/// leaves the carried state as it was. The entry must be post-squeeze and the exit is post-squeeze
/// with the output buffer dropped: the caller's next transcript operation must absorb (the
/// ladder's halves do). Returns the transcript, the claim and the point padded with zeros.
fn emit_counted_rounds(
    b: &mut LfmBuilder,
    t: WhirTranscript,
    claim: Ext,
    slots: &[impl AsRef<[Ext]>],
    active: &[Bit],
) -> (WhirTranscript, Ext, Vec<Ext>) {
    assert_eq!(slots.len(), active.len());
    let mut halves = t
        .squeezed_halves()
        .expect("a counted routine starts post-squeeze");
    let mut claim = claim;
    let zero = b.ext_const(&FEE::zero());
    let mut point = Vec::with_capacity(slots.len());
    for (evals, &a) in slots.iter().zip(active) {
        let evals = evals.as_ref();
        let mut tj = WhirTranscript::from_squeezed_halves(halves.clone());
        for e in evals {
            tj.absorb_ext(b, *e);
        }
        let r = tj.sample_ext(b);
        let next = super::whir_poly::emit_sumcheck_round(b, claim, evals, r);
        let fresh = tj.squeezed_halves().expect("a draw ends post-squeeze");
        for (h, f) in halves.iter_mut().zip(fresh) {
            *h = Felt(b.select(a, h.as_cell(), f.as_cell()).0.addr());
        }
        claim = b.select(a, claim.as_cell(), next.as_cell()).0.as_ext();
        point.push(b.select(a, zero.as_cell(), r.as_cell()).0.as_ext());
    }
    (WhirTranscript::from_squeezed_halves(halves), claim, point)
}

/// The fixture: absorb `claim0`, draw (the entry is post-squeeze), the counted routine, then
/// absorb the final claim and draw `r_next`. Publics: `m` (unless `Unpublished`), the final claim,
/// `r_next`, the outgoing state (two words), the padded point (`cap` words).
fn e1_program(mode: E1Mode, cap: usize) -> LfmProgram {
    let mut b = builder();
    let arena = b.declare_arena((2 + E1_DEG * E1_CAP + E1_CAP) as u32);
    let claim0 = b.hint_word(arena, 0).as_ext();
    let m = b.hint_felt(arena, 1);
    let slots: Vec<[Ext; E1_DEG]> = (0..cap)
        .map(|j| std::array::from_fn(|k| b.hint_word(arena, (2 + E1_DEG * j + k) as u32).as_ext()))
        .collect();
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"count");
    t.absorb_ext(&mut b, claim0);
    let _c0 = t.sample_ext(&mut b);
    let active = match mode {
        E1Mode::Straight => Vec::new(),
        E1Mode::Derived | E1Mode::Unpublished => e1_active_bits(&mut b, m, cap, E1_BITS),
        E1Mode::Checked(want) => {
            super::route2_counts::emit_count_is(&mut b, m, want);
            e1_active_bits(&mut b, m, cap, E1_BITS)
        }
        E1Mode::FreeBits => (0..cap)
            .map(|j| {
                let x = b.hint_felt(arena, (2 + E1_DEG * E1_CAP + j) as u32);
                // Boolean (x² = x), but free: the mutant's whole point.
                let sq = b.mul(x, x);
                b.assert_eq(sq, x);
                Bit(x.addr())
            })
            .collect(),
    };
    let (mut t, claim, point) = if mode == E1Mode::Straight {
        let mut point = Vec::with_capacity(cap);
        let mut claim = claim0;
        for evals in &slots {
            for e in evals {
                t.absorb_ext(&mut b, *e);
            }
            let r = t.sample_ext(&mut b);
            claim = super::whir_poly::emit_sumcheck_round(&mut b, claim, evals, r);
            point.push(r);
        }
        (t, claim, point)
    } else {
        emit_counted_rounds(&mut b, t, claim0, &slots, &active)
    };
    t.absorb_ext(&mut b, claim);
    let r_next = t.sample_ext(&mut b);
    let state = t.state_digest(&mut b);
    if !matches!(mode, E1Mode::Unpublished | E1Mode::Straight) {
        b.public(m.as_cell());
    }
    b.public(claim.as_cell());
    b.public(r_next.as_cell());
    publish_digest(&mut b, state);
    for p in point {
        b.public(p.as_cell());
    }
    compile(b.finish())
}

/// What the program publishes, minus `m`: final claim, `r_next`, state, the zero-padded point.
type E1Out = (FEE, FEE, [u8; 32], Vec<FEE>);

/// The host: the same prefix, `verify_rounds` over the live rounds `live` (slot indices, in order),
/// then the absorb and draw.
fn e1_host(claim0: &FEE, slots: &[[FEE; E1_DEG]], live: &[usize]) -> E1Out {
    use multilinear::sumcheck::{RoundProof, verify_rounds};
    let mut host = HostTranscript::new(&[]);
    host.append_bytes(b"count");
    host.append_field_element(claim0);
    let _c0: FEE = host.sample_field_element();
    let rounds: Vec<RoundProof<GoldilocksExtension>> = live
        .iter()
        .map(|&j| RoundProof {
            evaluations: slots[j].to_vec(),
        })
        .collect();
    let out = verify_rounds(&rounds, *claim0, E1_DEG, &mut host).expect("host rounds");
    host.append_field_element(&out.expected_evaluation);
    let r_next = host.sample_field_element();
    let mut point = out.point;
    point.resize(E1_CAP, FEE::zero());
    (out.expected_evaluation, r_next, host.state(), point)
}

/// Run and split the publics: (`m` if published, the rest).
fn e1_run(program: &LfmProgram, arena: Vec<LfmWord>, published_m: bool) -> (Option<u64>, E1Out) {
    let w = run_program(program, &[arena]);
    let (m, w) = if published_m {
        (Some(w[0][0].canonical()), &w[1..])
    } else {
        (None, &w[..])
    };
    let ext = |x: &LfmWord| word_as_ext(x).expect("an ext public");
    (
        m,
        (
            ext(&w[0]),
            ext(&w[1]),
            digest_bytes(&w[2..4]),
            w[4..].iter().map(ext).collect(),
        ),
    )
}

/// ★ 8e′ E1: one counted routine. A degree-3 round repeated `m` times, `m` from the statement
/// (published and compared by the outer verifier; range-checked; `m ≤ cap` asserted), each slot's
/// active bit DERIVED from `m` (`a_j = [m > j]`). Gate: the host's challenges, claim, next draw and
/// outgoing state for every `m ≤ cap` (0, 1 and 5 among them); dead slots have no effect; `m = cap+1`
/// and a huge `m` do not execute; a padded write is refused. Mutation: with free active bits, a lost
/// final round, an extra round and a skipped middle round (count kept) execute under the
/// statement's `m`; with `m` unpublished, a prover-chosen end counter does. The derived form gives
/// none of them. Prints the rows a slot costs by chip against the straight production round.
#[test]
fn route2_piece8e_counted_rounds() {
    under_lean(|_| {
        let claim0 = ext_from(0x8E00);
        let slots = e1_slots(0x8E10);
        let no_bits = [0u64; E1_CAP];
        let derived = e1_program(E1Mode::Derived, E1_CAP);
        validate(&derived).expect("admissible");

        // Completeness: every m ≤ cap is the host's; dead slots have no effect.
        for m in 0..=E1_CAP {
            let live: Vec<usize> = (0..m).collect();
            let want = e1_host(&claim0, &slots, &live);
            let (pm, out) = e1_run(
                &derived,
                e1_arena(&claim0, m as u64, &slots, &no_bits),
                true,
            );
            assert_eq!(pm, Some(m as u64), "m published");
            assert_eq!(
                out, want,
                "m = {m}: the host's claim, r_next, state and point"
            );
            let mut dead = slots.clone();
            for s in dead.iter_mut().skip(m) {
                s[0] += FEE::one();
                s[2] = ext_from(0xDEAD);
            }
            let (_, out) = e1_run(&derived, e1_arena(&claim0, m as u64, &dead, &no_bits), true);
            assert_eq!(out, want, "m = {m}: a dead slot's payload has no effect");
        }
        println!("R2P8E E1 host-equal for m = 0..={E1_CAP}; dead slots inert");
        // m = 0 carries the state unchanged: the claim is claim0 and the next draw is the one the
        // host makes straight after c0's squeeze and the claim's absorb.
        let (_, zero) = e1_run(&derived, e1_arena(&claim0, 0, &slots, &no_bits), true);
        assert_eq!(zero.0, claim0, "m = 0 leaves the claim");

        // Over capacity: no execution.
        for m in [
            E1_CAP as u64 + 1,
            1 << E1_BITS,
            u64::MAX - ((1 << 32) - 1), /* p − 1 */
        ] {
            let r = execute(&derived, &[e1_arena(&claim0, m, &slots, &no_bits)]);
            assert!(r.is_err(), "m = {m} must not execute");
        }

        // Forgeries against the statement m = 5.
        let stmt = 5usize;
        let honest = e1_host(&claim0, &slots, &(0..stmt).collect::<Vec<_>>());
        let forgeries: [(&str, Vec<usize>, [u64; E1_CAP]); 3] = [
            ("lost final round", vec![0, 1, 2, 3], [1, 1, 1, 1, 0, 0]),
            (
                "duplicated (extra) round",
                vec![0, 1, 2, 3, 4, 5],
                [1; E1_CAP],
            ),
            (
                "skipped middle round, count kept",
                vec![0, 1, 3, 4, 5],
                [1, 1, 0, 1, 1, 1],
            ),
        ];
        let free = e1_program(E1Mode::FreeBits, E1_CAP);
        validate(&free).expect("the mutant is admissible");
        for (name, live, bits) in &forgeries {
            let target = e1_host(&claim0, &slots, live);
            assert_ne!(target, honest, "{name}: a different schedule");
            // Mutant: free bits run the forged schedule under the statement's m.
            let (pm, out) = e1_run(&free, e1_arena(&claim0, stmt as u64, &slots, bits), true);
            assert_eq!(pm, Some(stmt as u64));
            // (The point is laid out by slot: a skipped slot's place is zero, the host's is compact.)
            assert_eq!(
                (&out.0, &out.1, &out.2),
                (&target.0, &target.1, &target.2),
                "{name}: ACCEPTED by the free-bits mutant"
            );
            // Derived: no counter value publishes the statement's m and reaches the forged outputs.
            for m in 0..=E1_CAP {
                let (pm, out) = e1_run(
                    &derived,
                    e1_arena(&claim0, m as u64, &slots, &no_bits),
                    true,
                );
                assert!(
                    !(pm == Some(stmt as u64)
                        && (&out.0, &out.1, &out.2) == (&target.0, &target.1, &target.2)),
                    "{name}: the derived form refuses (m = {m})"
                );
            }
            println!("R2P8E forgery '{name}': free-bits mutant ACCEPTS, derived REFUSES");
        }
        // A prover-chosen end counter: m = 4 under the statement's 5.
        let unpub = e1_program(E1Mode::Unpublished, E1_CAP);
        let (_, out) = e1_run(&unpub, e1_arena(&claim0, 4, &slots, &no_bits), false);
        assert_eq!(
            out,
            e1_host(&claim0, &slots, &[0, 1, 2, 3]),
            "unpublished: ACCEPTED"
        );
        let (pm, _) = e1_run(&derived, e1_arena(&claim0, 4, &slots, &no_bits), true);
        assert_ne!(
            pm,
            Some(stmt as u64),
            "derived: the outer comparison refuses m = 4"
        );
        println!(
            "R2P8E forgery 'prover-chosen end counter': unpublished mutant ACCEPTS, derived REFUSES"
        );

        // A padded write.
        let mut dirty = e1_program(E1Mode::Derived, E1_CAP);
        let row = dirty.groups.balu.real_rows;
        dirty
            .groups
            .balu
            .set(row, super::layout::balu::MULT, FE::one());
        let refusal = validate(&dirty).expect_err("a padded write");
        println!("R2P8E padded write refused: {refusal:?}");

        // Rows a slot costs (slope over one more slot), counted vs straight.
        let names = [
            "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
            "CAP", "CAP_READ",
        ];
        let slope = |mode: E1Mode| -> Vec<i64> {
            let hi = routed_rows(&e1_program(mode, E1_CAP));
            let lo = routed_rows(&e1_program(mode, E1_CAP - 1));
            hi.iter()
                .zip(&lo)
                .map(|(h, l)| *h as i64 - *l as i64)
                .collect()
        };
        let counted = slope(E1Mode::Derived);
        let straight = slope(E1Mode::Straight);
        let fmt = |v: &[i64]| -> String {
            names
                .iter()
                .zip(v)
                .filter(|(_, d)| **d != 0)
                .map(|(n, d)| format!("{n} {d}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let over: Vec<i64> = counted.iter().zip(&straight).map(|(c, s)| c - s).collect();
        println!(
            "R2P8E rows a slot: counted [{}] = {} | straight [{}] = {} | overhead [{}] = {}",
            fmt(&counted),
            counted.iter().sum::<i64>(),
            fmt(&straight),
            straight.iter().sum::<i64>(),
            fmt(&over),
            over.iter().sum::<i64>()
        );
    });
}

// ---------------------------------------------------------------------------
// Route-2 piece 8e′, slice E2: a mixed ladder step and a chunk-combine, rounds counted.
// ---------------------------------------------------------------------------

/// Trees `[3, 4, 4]` under the double ladder: table 0 is tree 0, table 1 is trees 1 and 2 (two chunks,
/// combined at one `s'`). Step 0 (parent 0, no round) descends every tree two layers; step 1 (parent
/// 2, two rounds) is MIXED: tree 0 descends one layer (odd exit, 3 coordinates), trees 1 and 2 two
/// (even exit, 4). Each step's rounds run through the counted routine at capacity [`E2_CAP`], their
/// count `m = parent` published and its active bits derived.
const E2_HEIGHTS: [usize; 3] = [3, 4, 4];
const E2_CAP: usize = 3;
const E2_BITS: usize = 2;

type HostTrees = Vec<Vec<multilinear::gkr::FractionLayer<GoldilocksExtension>>>;

fn e2_trees() -> HostTrees {
    use multilinear::gkr::FractionLayer;
    use multilinear::mle::Mle;
    E2_HEIGHTS
        .iter()
        .enumerate()
        .map(|(t, &k)| {
            let n = 1usize << k;
            let p: Vec<FEE> = (0..n)
                .map(|i| ext_from(0xE200 + 97 * t as u64 + 3 * i as u64))
                .collect();
            let q: Vec<FEE> = (0..n)
                .map(|i| ext_from(0xE2F0 + 89 * t as u64 + 5 * i as u64 + 1))
                .collect();
            let mut layers =
                vec![FractionLayer::new(Mle::new(p).unwrap(), Mle::new(q).unwrap()).unwrap()];
            while layers.last().unwrap().num_vars() > 0 {
                let next = layers.last().unwrap().fold().unwrap();
                layers.push(next);
            }
            layers.reverse();
            layers
        })
        .collect()
}

fn e2_outputs(trees: &HostTrees) -> Vec<(FEE, FEE)> {
    trees
        .iter()
        .map(|t| (t[0].p.evals()[0], t[0].q.evals()[0]))
        .collect()
}

/// The host's prover transcript up to the ladder: the seed, then the trees' outputs.
fn e2_prefix() -> HostTranscript {
    HostTranscript::new(&[])
}

fn e2_absorb_outputs(host: &mut HostTranscript, outputs: &[(FEE, FEE)]) {
    host.append_bytes(b"ladder");
    for (p, q) in outputs {
        host.append_field_element(p);
        host.append_field_element(q);
    }
}

/// What the host verifier leaves: tree 0's claim (odd exit), tree 1's (even exit), table 1's
/// combined claim at `s' ‖ P`, and the next draw and state.
struct E2Host {
    odd: multilinear::gkr::GkrClaim<GoldilocksExtension>,
    even: multilinear::gkr::GkrClaim<GoldilocksExtension>,
    combined: multilinear::gkr::GkrClaim<GoldilocksExtension>,
    r_next: FEE,
    state: [u8; 32],
}

fn e2_host(
    proof: &multilinear::gkr_lockstep::LockstepProof<GoldilocksExtension>,
    outputs: &[(FEE, FEE)],
) -> Result<E2Host, multilinear::Error> {
    use multilinear::whir_chain::GkrLadder;
    let mut host = e2_prefix();
    e2_absorb_outputs(&mut host, outputs);
    let inputs = multilinear::gkr_lockstep::verify(
        proof,
        outputs,
        &E2_HEIGHTS,
        GkrLadder::Double,
        &mut host,
    )?;
    let s: FEE = host.sample_field_element();
    let combined = stark::multilinear_table::batched::combine_chunk_claims(&inputs[1..3], &[s])
        .expect("combine");
    let r_next = host.sample_field_element();
    Ok(E2Host {
        odd: inputs[0].clone(),
        even: inputs[1].clone(),
        combined,
        r_next,
        state: host.state(),
    })
}

/// The arena: `[m_0, m_1, outputs (3 × 2), per step: CAP rounds × degree evaluations (dead slots
/// zero), halves × 4]`. `ms` are the counters the prover states.
fn e2_arena(
    proof: &multilinear::gkr_lockstep::LockstepProof<GoldilocksExtension>,
    outputs: &[(FEE, FEE)],
    ms: [u64; 2],
) -> Vec<LfmWord> {
    use multilinear::gkr_lockstep::ladder_steps;
    use multilinear::whir_chain::GkrLadder;
    let steps = ladder_steps(&E2_HEIGHTS, GkrLadder::Double);
    let mut a: Vec<LfmWord> = ms
        .iter()
        .map(|&m| super::word::base_word(FE::from(m)))
        .collect();
    for (p, q) in outputs {
        a.push(ext_word(p));
        a.push(ext_word(q));
    }
    for (layer, step) in proof.layers.iter().zip(&steps) {
        for j in 0..E2_CAP {
            for k in 0..step.degree {
                let v = layer
                    .sumcheck
                    .rounds
                    .get(j)
                    .map_or(FEE::zero(), |r| r.evaluations[k]);
                a.push(ext_word(&v));
            }
        }
        for h in &layer.halves {
            for v in [&h.p_lo, &h.p_hi, &h.q_lo, &h.q_hi] {
                a.push(ext_word(v));
            }
        }
    }
    a
}

/// How the E2 program binds its counts (review M-R2.1).
#[derive(Clone, Copy, PartialEq, Debug)]
enum E2Counts {
    /// The verifier-constant form: the program the verifier derives from the statement (the tree
    /// heights) asserts each stated `m` equal to the pinned planner's count
    /// (`route2_counts::ladder_counts`, `route2_counts::emit_count_is`).
    Checked,
    /// The public-vector form alone: `m` is published and only the verifier's
    /// `route2_counts::check_counts` compares it.
    Published,
}

/// The bounded ladder over the fixture's schedule (relations and halves are program constants of
/// this tuple position; the rounds are counted). Publics: m_0, m_1, the odd exit's point (padded,
/// `1 + CAP`), p, q; the even exit's point (`2 + CAP`), p, q; the combined point (`3 + CAP`), p, q;
/// c₁ and c₂ of the mixed step; r_next; the state (two words).
fn e2_program(counts: E2Counts) -> LfmProgram {
    use super::whir_batch::{emit_combine_chunks, emit_line, emit_relation};
    use super::whir_poly::{emit_challenge_powers, emit_eq_eval};
    use multilinear::gkr_lockstep::{Relation, ladder_steps};
    use multilinear::whir_chain::GkrLadder;
    let steps = ladder_steps(&E2_HEIGHTS, GkrLadder::Double);
    let mut b = builder();
    let len = 2
        + 2 * E2_HEIGHTS.len()
        + steps
            .iter()
            .map(|s| E2_CAP * s.degree + 4 * s.halves())
            .sum::<usize>();
    let arena = b.declare_arena(len as u32);
    let mut at = 0u32;
    let mut next = |b: &mut LfmBuilder| {
        at += 1;
        b.hint_word(arena, at - 1)
    };
    let ms: Vec<Felt> = (0..steps.len()).map(|_| next(&mut b).0).map(Felt).collect();
    if counts == E2Counts::Checked {
        let want = super::route2_counts::ladder_counts(&E2_HEIGHTS, GkrLadder::Double);
        for (&m, &w) in ms.iter().zip(&want) {
            super::route2_counts::emit_count_is(&mut b, m, w);
        }
    }
    let outputs: Vec<(Ext, Ext)> = (0..E2_HEIGHTS.len())
        .map(|_| (next(&mut b).as_ext(), next(&mut b).as_ext()))
        .collect();
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"ladder");
    for &(p, q) in &outputs {
        t.absorb_ext(&mut b, p);
        t.absorb_ext(&mut b, q);
    }
    let zero = b.ext_const(&FEE::zero());
    let mut running: Vec<(Ext, Ext)> = outputs.clone();
    let mut leaves: Vec<Option<(Vec<Ext>, Ext, Ext)>> = vec![None; E2_HEIGHTS.len()];
    // The previous step's point, padded with zeros to the round capacity (dead coordinates pair
    // with dead rounds, both zero: their eq factor is one).
    let mut point: Vec<Ext> = vec![zero; E2_CAP];
    let mut mixed: Option<(Ext, Ext)> = None;
    for (s, step) in steps.iter().enumerate() {
        let slots: Vec<Vec<Ext>> = (0..E2_CAP)
            .map(|_| (0..step.degree).map(|_| next(&mut b).as_ext()).collect())
            .collect();
        let halves: Vec<[Ext; 4]> = (0..step.halves())
            .map(|_| std::array::from_fn(|_| next(&mut b).as_ext()))
            .collect();
        let mu = t.sample_ext(&mut b);
        let weights = emit_challenge_powers(&mut b, mu, 2 * step.relations.len());
        let mut claimed: Option<Ext> = None;
        for (k, &(a, _)) in step.relations.iter().enumerate() {
            let (p, q) = running[a];
            let with_p = match claimed {
                None => p,
                Some(acc) => b.emul_add(weights[2 * k], p, acc),
            };
            claimed = Some(b.emul_add(weights[2 * k + 1], q, with_p));
        }
        let active = e1_active_bits(&mut b, ms[s], E2_CAP, E2_BITS);
        let (t2, residual, rounds) =
            emit_counted_rounds(&mut b, t, claimed.expect("a tree"), &slots, &active);
        t = t2;
        for h in &halves {
            for v in h {
                t.absorb_ext(&mut b, *v);
            }
        }
        let c1 = t.sample_ext(&mut b);
        let c2 = step.draws_second_challenge().then(|| t.sample_ext(&mut b));
        let eq_at = emit_eq_eval(&mut b, &point, &rounds);
        let relation = emit_relation(&mut b, &weights, &step.relations, &halves);
        let expected = b.emul(eq_at, relation);
        b.assert_eq_ext(expected, residual);
        let single: Vec<Ext> = std::iter::once(c1).chain(rounds.iter().copied()).collect();
        let double: Option<Vec<Ext>> =
            c2.map(|c2| [c1, c2].into_iter().chain(rounds.iter().copied()).collect());
        let mut h = 0;
        for &(a, relation) in &step.relations {
            let reached = match relation {
                Relation::Single => {
                    let [p_lo, p_hi, q_lo, q_hi] = halves[h];
                    running[a] = (
                        emit_line(&mut b, p_lo, p_hi, c1),
                        emit_line(&mut b, q_lo, q_hi, c1),
                    );
                    &single
                }
                Relation::Double => {
                    let c2 = c2.expect("c₂");
                    let [p0l, p0h, q0l, q0h] = halves[h];
                    let [p1l, p1h, q1l, q1h] = halves[h + 1];
                    let p0 = emit_line(&mut b, p0l, p0h, c1);
                    let p1 = emit_line(&mut b, p1l, p1h, c1);
                    let q0 = emit_line(&mut b, q0l, q0h, c1);
                    let q1 = emit_line(&mut b, q1l, q1h, c1);
                    running[a] = (emit_line(&mut b, p0, p1, c2), emit_line(&mut b, q0, q1, c2));
                    double.as_ref().expect("a double point")
                }
            };
            h += relation.halves();
            if E2_HEIGHTS[a] == step.parent + relation.layers() {
                leaves[a] = Some((reached.clone(), running[a].0, running[a].1));
            }
        }
        if step.relations.iter().any(|r| r.1 == Relation::Single) {
            mixed = Some((c1, c2.expect("a mixed step draws c₂")));
        }
        // The next step's point, cut back to the round capacity (its live part is `parent` long).
        point = double.unwrap_or(single);
        point.truncate(E2_CAP);
    }
    let odd = leaves[0].clone().expect("tree 0 reaches its input");
    let even = leaves[1].clone().expect("tree 1 reaches its input");
    let chunks = [even.clone(), leaves[2].clone().expect("tree 2")];
    let s = t.sample_ext(&mut b);
    let combined = emit_combine_chunks(&mut b, &chunks, &[s]);
    let r_next = t.sample_ext(&mut b);
    let state = t.state_digest(&mut b);
    for m in &ms {
        b.public(m.as_cell());
    }
    for (pt, p, q) in [&odd, &even, &combined] {
        for x in pt {
            b.public(x.as_cell());
        }
        b.public(p.as_cell());
        b.public(q.as_cell());
    }
    let (c1, c2) = mixed.expect("a mixed step");
    b.public(c1.as_cell());
    b.public(c2.as_cell());
    b.public(r_next.as_cell());
    publish_digest(&mut b, state);
    compile(b.finish())
}

/// The program's publics split: ms, (odd point, p, q), (even …), (combined …), c₁, c₂, r_next, state.
#[allow(clippy::type_complexity)]
fn e2_split(
    w: &[LfmWord],
) -> (
    Vec<u64>,
    [(Vec<FEE>, FEE, FEE); 3],
    (FEE, FEE),
    FEE,
    [u8; 32],
) {
    let ext = |x: &LfmWord| word_as_ext(x).expect("an ext public");
    let ms = vec![w[0][0].canonical(), w[1][0].canonical()];
    let mut at = 2;
    let mut claim = |len: usize| {
        let pt: Vec<FEE> = w[at..at + len].iter().map(ext).collect();
        let c = (pt, ext(&w[at + len]), ext(&w[at + len + 1]));
        at += len + 2;
        c
    };
    let claims = [claim(1 + E2_CAP), claim(2 + E2_CAP), claim(3 + E2_CAP)];
    let c = (ext(&w[at]), ext(&w[at + 1]));
    let r = ext(&w[at + 2]);
    (ms, claims, c, r, digest_bytes(&w[at + 3..at + 5]))
}

/// A padded point equals the host's: its prefix is the host point and its tail zero.
fn e2_point_is(padded: &[FEE], host: &[FEE]) -> bool {
    padded.len() >= host.len()
        && &padded[..host.len()] == host
        && padded[host.len()..].iter().all(|x| *x == FEE::zero())
}

/// ★ 8e′ E2: a mixed ladder step (single + double) and a chunk-combine with counted rounds, against
/// the host's `gkr_lockstep::verify` and `combine_chunk_claims` on a real proof: the odd and even
/// exit points and claims, both line challenges of the mixed step, the combined `q̃` (and `p̃`, point),
/// the next draw and state. Refused: a tampered round evaluation (the step's residual check), a
/// stated count that is not the statement's (published m), a count past capacity.
#[test]
fn route2_piece8e_mixed_ladder_and_combine() {
    use multilinear::whir_chain::GkrLadder;
    under_lean(|_| {
        let trees = e2_trees();
        let outputs = e2_outputs(&trees);
        let mut prover = e2_prefix();
        e2_absorb_outputs(&mut prover, &outputs);
        let refs: Vec<&[multilinear::gkr::FractionLayer<GoldilocksExtension>]> =
            trees.iter().map(|t| t.as_slice()).collect();
        let (proof, _) =
            multilinear::gkr_lockstep::prove(&refs, GkrLadder::Double, &mut prover).expect("prove");
        let host = e2_host(&proof, &outputs).expect("the host accepts");
        // The schedule: step 1 is mixed, the exits are odd and even.
        let steps = multilinear::gkr_lockstep::ladder_steps(&E2_HEIGHTS, GkrLadder::Double);
        let ms = [steps[0].parent as u64, steps[1].parent as u64];
        assert_eq!(ms, [0, 2]);
        assert_eq!((host.odd.point.len(), host.even.point.len()), (3, 4));
        // The verifier's derivation from the statement (the heights) through the pinned planner.
        let derived = super::route2_counts::ladder_counts(&E2_HEIGHTS, GkrLadder::Double);
        assert_eq!(derived, ms.to_vec());
        let program = e2_program(E2Counts::Checked);
        validate(&program).expect("admissible");
        let w = run_program(&program, &[e2_arena(&proof, &outputs, ms)]);
        let (pms, [odd, even, comb], (c1, c2), r_next, state) = e2_split(&w);
        assert_eq!(pms, ms.to_vec(), "the counts published");
        super::route2_counts::check_counts("E2 bin", &pms, &derived)
            .expect("the verifier accepts the statement's counts");
        for (name, l1, h) in [
            ("odd exit", &odd, &host.odd),
            ("even exit", &even, &host.even),
            ("combined", &comb, &host.combined),
        ] {
            assert!(e2_point_is(&l1.0, &h.point), "{name}: point");
            assert_eq!((l1.1, l1.2), (h.p, h.q), "{name}: p, q");
        }
        // Both line challenges of the mixed step are the host's: c₁ heads the odd exit's point, c₁ ‖ c₂
        // the even exit's.
        assert_eq!((c1, c2), (host.even.point[0], host.even.point[1]), "c₁, c₂");
        assert_eq!(c1, host.odd.point[0], "c₁ on the single relation");
        assert_eq!(r_next, host.r_next, "the next draw");
        assert_eq!(state, host.state, "the outgoing state");
        println!(
            "R2P8E E2 host-equal: odd exit {} coords, even {} coords, combined q̃ and the next draw",
            host.odd.point.len(),
            host.even.point.len()
        );

        // A tampered round evaluation: the host refuses, the program does not execute.
        let mut bad = proof.clone();
        bad.layers[1].sumcheck.rounds[1].evaluations[2] += FEE::one();
        assert!(e2_host(&bad, &outputs).is_err(), "the host refuses");
        assert!(
            execute(&program, &[e2_arena(&bad, &outputs, ms)]).is_err(),
            "the residual check refuses it"
        );
        // A stated count not the statement's: m_1 = 1 drops the last round. The verifier-derived
        // program asserts the derived count: no execution.
        let wrong = execute(&program, &[e2_arena(&proof, &outputs, [0, 1])]);
        assert!(wrong.is_err(), "the checked program refuses m_1 = 1");
        // The published form: it either fails the residual check or publishes m_1 = 1, which the
        // verifier's comparison refuses.
        let published = e2_program(E2Counts::Published);
        match execute(&published, &[e2_arena(&proof, &outputs, [0, 1])]) {
            Err(e) => println!("R2P8E E2 m_1 = 1 refused in execution: {e:?}"),
            Ok(x) => {
                let w: Vec<LfmWord> = x.public_words.iter().map(|(_, w)| *w).collect();
                let refused =
                    super::route2_counts::check_counts("E2 bin", &e2_split(&w).0, &derived)
                        .expect_err("the verifier refuses the stated counts");
                println!("R2P8E E2 m_1 = 1: {refused}");
            }
        }
        // Past capacity: m_1 = 4 does not execute.
        assert!(execute(&program, &[e2_arena(&proof, &outputs, [0, 4])]).is_err());
        let rows = routed_rows(&program);
        println!(
            "R2P8E E2 rows {rows:?} total {}",
            rows.iter().sum::<usize>()
        );
    });
}

/// ★ Review M-R2.1: a bounded routine's count is compared at the verifier, against the value the
/// verifier derives from the statement through the pinned planner — not by a test assertion. The
/// statement is E2's bin (tree heights `[3, 4, 4]`, double ladder): its step 1 runs
/// `ladder_counts(..)[1] = 2` rounds. The counted routine run for that step at `m = 1`
/// EXECUTES (nothing inside it knows the statement) and publishes 1:
/// - public-vector form: `check_counts` against the derivation refuses it, naming the position;
/// - verifier-constant form: the program the verifier derives asserts `m` equal to the derived
///   count, so `m = 1` has no execution, while `m = 2` runs host-equal.
#[test]
fn route2_counts_are_compared_at_the_verifier() {
    use super::route2_counts::{check_counts, ladder_counts};
    use multilinear::whir_chain::GkrLadder;
    under_lean(|_| {
        let derived = ladder_counts(&E2_HEIGHTS, GkrLadder::Double);
        assert_eq!(derived, vec![0, 2], "the statement's schedule");
        let want = derived[1];
        let claim0 = ext_from(0x8E00);
        let slots = e1_slots(0x8E10);
        let no_bits = [0u64; E1_CAP];
        let arena = |m: u64| e1_arena(&claim0, m, &slots, &no_bits);

        // Public-vector form: m − 1 executes and is published; the verifier refuses it.
        let published = e1_program(E1Mode::Derived, E1_CAP);
        let (pm, _) = e1_run(&published, arena(want - 1), true);
        assert_eq!(pm, Some(want - 1), "the routine executes m − 1 and says so");
        let stated = [derived[0], pm.expect("published")];
        let refused = check_counts("E2 bin", &stated, &derived).expect_err("the verifier refuses");
        assert!(
            refused.contains("count 1 is 1, the statement's schedule says 2"),
            "{refused}"
        );
        check_counts("E2 bin", &[derived[0], want], &derived).expect("the statement's count");
        // Shape: a missing or an extra step is refused too.
        assert!(check_counts("E2 bin", &[0], &derived).is_err());
        assert!(check_counts("E2 bin", &[0, 2, 4], &derived).is_err());
        println!("R2 M-R2.1 public form: m = {} refused: {refused}", want - 1);

        // Verifier-constant form: the derived count is a constant of the derived program.
        let checked = e1_program(E1Mode::Checked(want), E1_CAP);
        validate(&checked).expect("admissible");
        assert!(
            execute(&checked, &[arena(want - 1)]).is_err(),
            "m − 1 has no execution"
        );
        assert!(execute(&checked, &[arena(want + 1)]).is_err(), "nor m + 1");
        let (pm, out) = e1_run(&checked, arena(want), true);
        assert_eq!(pm, Some(want));
        let live: Vec<usize> = (0..want as usize).collect();
        assert_eq!(out, e1_host(&claim0, &slots, &live), "m = 2 is the host's");
        println!(
            "R2 M-R2.1 constant form: m = {} has no execution, m = {want} host-equal",
            want - 1
        );
    });
}

// ---------------------------------------------------------------------------
// Route-2 piece 8e′, slice E3: a challenge hand-off across the counted routine's boundary.
// ---------------------------------------------------------------------------

/// How the E3 program hands off.
#[derive(Clone, Copy, PartialEq, Debug)]
enum E3Mode {
    /// The design: the full replay state (segment, length, buffer, cursor) carried through the
    /// slots' MUX; the challenge imported as `Σ_j (a_j − a_{j+1})·r_j`, the round at ordinal `m − 1`.
    Honest,
    /// MUTANT: the exit carries the digest only (E1's `from_squeezed_halves`, buffer dropped).
    DigestOnly,
    /// MUTANT: buffer carried, cursor reset to the buffer's start.
    CursorReset,
    /// MUTANT: the imported challenge is a free hinted word.
    FreeImport,
    /// MUTANT: the import reads ordinal `m` (one past the last live round: the first dead slot),
    /// weight `a_{j-1} − a_j` with `a_{-1} = 1`.
    OffByOne,
}

const E3_K: u64 = 0xE3;

/// Select between two replay states at one cursor: `a ? new : old` on every carried cell.
fn e3_mux_state(
    b: &mut LfmBuilder,
    a: Bit,
    old: &super::transcript_replay::SqueezedState,
    new: &super::transcript_replay::SqueezedState,
) -> super::transcript_replay::SqueezedState {
    assert_eq!(
        old.out_pos, new.out_pos,
        "a state selects only at one cursor"
    );
    assert_eq!(
        old.buf.is_some(),
        new.buf.is_some(),
        "both buffered or neither"
    );
    let halves = old
        .halves
        .iter()
        .zip(&new.halves)
        .map(|(o, n)| Felt(b.select(a, o.as_cell(), n.as_cell()).0.addr()))
        .collect();
    let buf = old.buf.zip(new.buf).map(|(o, n)| {
        let cells: Vec<_> = o
            .cells()
            .iter()
            .zip(n.cells())
            .map(|(x, y)| b.select(a, *x, *y).0)
            .collect();
        WrapDigest::from_cells(&cells)
    });
    super::transcript_replay::SqueezedState {
        halves,
        buf,
        out_pos: new.out_pos,
    }
}

/// E1's fixture prefix, the counted rounds carrying the full state, then the consumer: the imported
/// challenge `r_last`, the NEXT NATIVE DRAW straight after the routine (no absorb: it reads the
/// carried buffer at the carried cursor), `out = r_last·K + next`, absorb `out`, draw `r2`. Publics:
/// m, r_last, next, out, r2, the state at the exit (two words), the final state (two words).
fn e3_program(mode: E3Mode) -> LfmProgram {
    let mut b = builder();
    let arena = b.declare_arena((2 + E1_DEG * E1_CAP + 1) as u32);
    let claim0 = b.hint_word(arena, 0).as_ext();
    let m = b.hint_felt(arena, 1);
    let slots: Vec<[Ext; E1_DEG]> = (0..E1_CAP)
        .map(|j| std::array::from_fn(|k| b.hint_word(arena, (2 + E1_DEG * j + k) as u32).as_ext()))
        .collect();
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"count");
    t.absorb_ext(&mut b, claim0);
    let _c0 = t.sample_ext(&mut b);
    let active = e1_active_bits(&mut b, m, E1_CAP, E1_BITS);
    let mut state = t.squeezed_state().expect("post-squeeze entry");
    let mut claim = claim0;
    let mut rs = Vec::with_capacity(E1_CAP);
    for (evals, &a) in slots.iter().zip(&active) {
        // Each slot resumes at the carried state; a round absorbs first, so its own buffer use
        // starts fresh, exactly as the host's.
        let mut tj = WhirTranscript::from_squeezed_state(state.clone());
        for e in evals {
            tj.absorb_ext(&mut b, *e);
        }
        let r = tj.sample_ext(&mut b);
        let next = super::whir_poly::emit_sumcheck_round(&mut b, claim, evals, r);
        let fresh = tj.squeezed_state().expect("a draw ends post-squeeze");
        state = e3_mux_state(&mut b, a, &state, &fresh);
        claim = b.select(a, claim.as_cell(), next.as_cell()).0.as_ext();
        rs.push(r);
    }
    let mut exit = state.clone();
    match mode {
        E3Mode::DigestOnly => {
            exit.buf = None;
            exit.out_pos = super::keccak_host::SQUEEZE_LEN;
        }
        E3Mode::CursorReset => exit.out_pos = 0,
        _ => {}
    }
    let mut t = WhirTranscript::from_squeezed_state(exit);
    // The import: one-hot at ordinal m − 1 from the derived bits (a_cap = 0 is asserted).
    let zero_f = b.felt_const(FE::zero());
    let one_f = b.felt_const(FE::one());
    // a_k over k = −1 ..= cap: a_{−1} = 1 (one-past at m = 0 reads slot 0), a_cap = 0.
    let bit = |k: isize| match usize::try_from(k) {
        Err(_) => one_f,
        Ok(k) if k < E1_CAP => active[k].as_felt(),
        Ok(_) => zero_f,
    };
    let mut r_last = b.ext_const(&FEE::zero());
    for (j, &r) in rs.iter().enumerate() {
        let j = j as isize;
        let (lo, hi) = match mode {
            E3Mode::OffByOne => (j - 1, j),
            _ => (j, j + 1),
        };
        let (a_lo, a_hi) = (bit(lo), bit(hi));
        let onehot = b.sub(a_lo, a_hi);
        let term = b.emul_base(r, onehot);
        r_last = b.eadd(r_last, term);
    }
    if mode == E3Mode::FreeImport {
        r_last = b.hint_word(arena, (2 + E1_DEG * E1_CAP) as u32).as_ext();
    }
    let exit_state = t.state_digest(&mut b);
    let next = t.sample_ext(&mut b);
    let k = b.ext_const(&FEE::from(E3_K));
    let out = b.emul_add(r_last, k, next);
    t.absorb_ext(&mut b, out);
    let r2 = t.sample_ext(&mut b);
    let fin = t.state_digest(&mut b);
    b.public(m.as_cell());
    for c in [r_last, next, out, r2] {
        b.public(c.as_cell());
    }
    publish_digest(&mut b, exit_state);
    publish_digest(&mut b, fin);
    compile(b.finish())
}

/// (r_last, next, out, r2, exit state, final state).
type E3Out = (FEE, FEE, FEE, FEE, [u8; 32], [u8; 32]);

/// The challenge the FIRST DEAD slot (ordinal `m`) draws: the host after `m` live rounds absorbs
/// slot `m`'s evaluations and samples, exactly what the bounded program computes there before
/// its MUX discards it.
fn e3_host_dead_draw(claim0: &FEE, slots: &[[FEE; E1_DEG]], m: usize) -> FEE {
    use multilinear::sumcheck::{RoundProof, verify_rounds};
    let mut host = HostTranscript::new(&[]);
    host.append_bytes(b"count");
    host.append_field_element(claim0);
    let _c0: FEE = host.sample_field_element();
    let rounds: Vec<RoundProof<GoldilocksExtension>> = slots[..m]
        .iter()
        .map(|s| RoundProof {
            evaluations: s.to_vec(),
        })
        .collect();
    let _ = verify_rounds(&rounds, *claim0, E1_DEG, &mut host).expect("rounds");
    for e in &slots[m] {
        host.append_field_element(e);
    }
    host.sample_field_element()
}

fn e3_host(claim0: &FEE, slots: &[[FEE; E1_DEG]], m: usize) -> E3Out {
    use multilinear::sumcheck::{RoundProof, verify_rounds};
    let mut host = HostTranscript::new(&[]);
    host.append_bytes(b"count");
    host.append_field_element(claim0);
    let _c0: FEE = host.sample_field_element();
    let rounds: Vec<RoundProof<GoldilocksExtension>> = slots[..m]
        .iter()
        .map(|s| RoundProof {
            evaluations: s.to_vec(),
        })
        .collect();
    let claim = verify_rounds(&rounds, *claim0, E1_DEG, &mut host).expect("rounds");
    let r_last = claim.point.last().copied().unwrap_or(FEE::zero());
    let exit_state = host.state();
    let next: FEE = host.sample_field_element();
    let out = r_last * FEE::from(E3_K) + next;
    host.append_field_element(&out);
    let r2 = host.sample_field_element();
    (r_last, next, out, r2, exit_state, host.state())
}

fn e3_run(program: &LfmProgram, arena: Vec<LfmWord>) -> (u64, E3Out) {
    let w = run_program(program, &[arena]);
    let ext = |x: &LfmWord| word_as_ext(x).expect("an ext public");
    (
        w[0][0].canonical(),
        (
            ext(&w[1]),
            ext(&w[2]),
            ext(&w[3]),
            ext(&w[4]),
            digest_bytes(&w[5..7]),
            digest_bytes(&w[7..9]),
        ),
    )
}

/// ★ 8e′ E3: a challenge derived inside the counted routine (the round at ordinal m − 1, its index
/// from the statement's m) is consumed by the next routine, which also resumes the transcript with a
/// draw that reads the carried squeeze buffer at the carried cursor. Gate: the imported challenge,
/// the next native draw, the consumer's output, the draw after it and both states equal the host's
/// for every m ≤ cap. Refused / load-bearing: a substituted challenge (free import: accepted by the
/// mutant, not reachable by the design), the wrong ordinal, a digest-only exit (buffer dropped) and a
/// reset cursor — the last two leave the exit's state digest unchanged and move the next draw.
#[test]
fn route2_piece8e_challenge_hand_off() {
    under_lean(|_| {
        let claim0 = ext_from(0xE300);
        let slots = e1_slots(0xE310);
        let arena = |m: u64, sub: FEE| {
            let mut a = e1_arena(&claim0, m, &slots, &[]);
            a.push(ext_word(&sub));
            a
        };
        let honest = e3_program(E3Mode::Honest);
        validate(&honest).expect("admissible");
        for m in 0..=E1_CAP {
            let want = e3_host(&claim0, &slots, m);
            let (pm, got) = e3_run(&honest, arena(m as u64, FEE::zero()));
            assert_eq!(pm, m as u64);
            assert_eq!(
                got, want,
                "m = {m}: import, next draw, output, r2, both states"
            );
        }
        println!("R2P8E E3 host-equal for m = 0..={E1_CAP}: import, next native draw, states");

        let m = 5usize;
        let want = e3_host(&claim0, &slots, m);
        // A substituted challenge: the free-import mutant executes it and moves everything after.
        let sub = ext_from(0x5B5B);
        let free = e3_program(E3Mode::FreeImport);
        let (_, got) = e3_run(&free, arena(m as u64, sub));
        assert_eq!(got.0, sub, "the mutant ACCEPTS a substituted challenge");
        assert_ne!(got.2, want.2, "and the consumer's output moves");
        // The design has no input for it: the same substitution in the arena changes nothing.
        let (_, got) = e3_run(&honest, arena(m as u64, sub));
        assert_eq!(got, want, "the design ignores a substituted word");
        // The wrong ordinal: one past the last live round, i.e. the first dead slot's challenge
        // (slot m = 5 here, computed but discarded by the MUX); the honest import reads slot 4.
        let (_, got) = e3_run(&e3_program(E3Mode::OffByOne), arena(m as u64, FEE::zero()));
        let dead = e3_host_dead_draw(&claim0, &slots, m);
        assert_eq!(
            got.0, dead,
            "the mutant imports slot {m}'s (dead) challenge"
        );
        assert_ne!(got.0, want.0, "ordinal m is not the live round m − 1");
        assert_ne!(got.2, want.2, "and the consumer's output moves");
        println!("R2P8E E3 OffByOne imports dead slot {m}'s draw: refused at the comparison");
        // The digest alone cannot tell the cursor: both mutants publish the honest exit state and
        // draw another `next`.
        for mode in [E3Mode::DigestOnly, E3Mode::CursorReset] {
            let (_, got) = e3_run(&e3_program(mode), arena(m as u64, FEE::zero()));
            assert_eq!(got.4, want.4, "{mode:?}: the exit digest is the host's");
            assert_ne!(got.1, want.1, "{mode:?}: the next native draw is not");
            println!(
                "R2P8E E3 {mode:?}: exit digest equal, next draw differs (refused at the comparison)"
            );
        }
        let rows = routed_rows(&honest);
        println!(
            "R2P8E E3 rows {rows:?} total {}",
            rows.iter().sum::<usize>()
        );
    });
}

// ---------------------------------------------------------------------------
// Route-2 parity slice (D-ROUTE2-PARITY-astra, option b): every live ladder step draws c₂.
// ---------------------------------------------------------------------------

/// Step slots of the parity fixture: its two live steps and one dead carry.
const PB_CAP: usize = 3;
/// ξ's coordinates drawn after s′ (a short ξ).
const PB_XI: usize = 2;

/// How the parity program draws its line challenges and runs its steps.
#[derive(Clone, Copy, PartialEq, Debug)]
enum PbMode {
    /// Option (b), the steps after the first as counted slots (one dead carry), E3's state MUX.
    Counted,
    /// Option (b), every step straight (no slot, no MUX): the row baseline of the draw rule.
    StraightEvery,
    /// Today's rule (c₂ only with a two-layer tree), every step straight.
    StraightToday,
}

fn pb_trees(heights: &[usize]) -> HostTrees {
    use multilinear::gkr::FractionLayer;
    use multilinear::mle::Mle;
    heights
        .iter()
        .enumerate()
        .map(|(t, &k)| {
            let n = 1usize << k;
            let p: Vec<FEE> = (0..n)
                .map(|i| ext_from(0xB000 + 97 * t as u64 + 3 * i as u64))
                .collect();
            let q: Vec<FEE> = (0..n)
                .map(|i| ext_from(0xB0F0 + 89 * t as u64 + 5 * i as u64 + 1))
                .collect();
            let mut layers =
                vec![FractionLayer::new(Mle::new(p).unwrap(), Mle::new(q).unwrap()).unwrap()];
            while layers.last().unwrap().num_vars() > 0 {
                let next = layers.last().unwrap().fold().unwrap();
                layers.push(next);
            }
            layers.reverse();
            layers
        })
        .collect()
}

/// What the native verifier leaves under `draw`: each tree's input claim, table 1's (trees 1, 2 as
/// two chunks) combined claim at s′, ξ, λ and the state.
struct PbHost {
    inputs: Vec<multilinear::gkr::GkrClaim<GoldilocksExtension>>,
    combined: multilinear::gkr::GkrClaim<GoldilocksExtension>,
    s: FEE,
    xi: Vec<FEE>,
    lambda: FEE,
    state: [u8; 32],
}

fn pb_host(
    proof: &multilinear::gkr_lockstep::LockstepProof<GoldilocksExtension>,
    outputs: &[(FEE, FEE)],
    heights: &[usize],
    form: multilinear::whir_chain::GkrLadder,
) -> Result<PbHost, multilinear::Error> {
    let mut host = e2_prefix();
    e2_absorb_outputs(&mut host, outputs);
    let inputs = multilinear::gkr_lockstep::verify(proof, outputs, heights, form, &mut host)?;
    let s: FEE = host.sample_field_element();
    let combined = stark::multilinear_table::batched::combine_chunk_claims(&inputs[1..3], &[s])
        .expect("combine");
    let xi: Vec<FEE> = (0..PB_XI).map(|_| host.sample_field_element()).collect();
    for v in [&inputs[0].p, &inputs[0].q, &combined.p, &combined.q] {
        host.append_field_element(v);
    }
    let lambda = host.sample_field_element();
    Ok(PbHost {
        inputs,
        combined,
        s,
        xi,
        lambda,
        state: host.state(),
    })
}

/// The fixture's slots: live slot `k` is the schedule's step, a dead one the nominal step at parent
/// `2k` with every tree two layers.
fn pb_slots(heights: &[usize], mode: PbMode) -> Vec<multilinear::gkr_lockstep::LadderStep> {
    use multilinear::gkr_lockstep::{LadderStep, Relation, ladder_steps};
    use multilinear::whir_chain::GkrLadder;
    let mut steps = ladder_steps(heights, GkrLadder::Double);
    if mode == PbMode::Counted {
        for k in steps.len()..PB_CAP {
            steps.push(LadderStep {
                parent: 2 * k,
                degree: Relation::Double.degree(),
                relations: (0..heights.len()).map(|a| (a, Relation::Double)).collect(),
            });
        }
    }
    steps
}

/// Arena: outputs (`2` a tree), then per slot its rounds (`parent × degree`) and halves (`4`
/// each); a dead slot's words are zero.
fn pb_arena(
    proof: &multilinear::gkr_lockstep::LockstepProof<GoldilocksExtension>,
    outputs: &[(FEE, FEE)],
    slots: &[multilinear::gkr_lockstep::LadderStep],
) -> Vec<LfmWord> {
    let mut a = Vec::new();
    for (p, q) in outputs {
        a.push(ext_word(p));
        a.push(ext_word(q));
    }
    for (k, step) in slots.iter().enumerate() {
        match proof.layers.get(k) {
            Some(layer) => {
                for r in &layer.sumcheck.rounds {
                    a.extend(r.evaluations.iter().map(ext_word));
                }
                for h in &layer.halves {
                    for v in [&h.p_lo, &h.p_hi, &h.q_lo, &h.q_hi] {
                        a.push(ext_word(v));
                    }
                }
            }
            None => a.extend(
                std::iter::repeat_n(FEE::zero(), step.parent * step.degree + 4 * step.halves())
                    .map(|v| ext_word(&v)),
            ),
        }
    }
    a
}

/// The parity fixture's program over `heights` (tree 0 = table 0, trees 1, 2 = table 1's two
/// chunks) in `mode`. After the ladder: s′, table 1's chunks combined, ξ, table 0's and table 1's
/// pairs absorbed, λ. Publics: each tree's input point, p, q (tree order); the combined point, p̃,
/// q̃; s′; ξ; λ; the state. Returns the program and the exit cursor and buffer presence just before
/// s′ (an emit-time property).
fn pb_program(heights: &[usize], mode: PbMode) -> (LfmProgram, (usize, bool)) {
    use super::route2_counts::{emit_active_bits, mux_squeezed_state};
    use super::whir_batch::{emit_combine_chunks, emit_line, emit_relation};
    use super::whir_poly::{emit_challenge_powers, emit_eq_eval};
    use multilinear::gkr_lockstep::Relation;
    let slots = pb_slots(heights, mode);
    let live = multilinear::gkr_lockstep::ladder_steps(
        heights,
        multilinear::whir_chain::GkrLadder::Double,
    )
    .len();
    let every = mode != PbMode::StraightToday;
    let mut b = builder();
    let len = 2 * heights.len()
        + slots
            .iter()
            .map(|s| s.parent * s.degree + 4 * s.halves())
            .sum::<usize>();
    let arena = b.declare_arena(len as u32);
    let mut at = 0u32;
    let mut next = |b: &mut LfmBuilder| {
        at += 1;
        b.hint_word(arena, at - 1).as_ext()
    };
    let outputs: Vec<(Ext, Ext)> = (0..heights.len())
        .map(|_| (next(&mut b), next(&mut b)))
        .collect();
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"ladder");
    for &(p, q) in &outputs {
        t.absorb_ext(&mut b, p);
        t.absorb_ext(&mut b, q);
    }
    let zero = b.ext_const(&FEE::zero());
    // The count is the statement's step count, a verifier constant; its bits gate the slots.
    let count = b.felt_const(FE::from(live as u64));
    let active = (mode == PbMode::Counted).then(|| emit_active_bits(&mut b, count, PB_CAP, 2));
    let mut running = outputs.clone();
    let mut leaves: Vec<Option<(Vec<Ext>, Ext, Ext)>> = vec![None; heights.len()];
    let mut padded: Vec<Ext> = vec![zero; 2 * PB_CAP];
    let mut state = None;
    for (k, step) in slots.iter().enumerate() {
        let evals: Vec<Vec<Ext>> = (0..step.parent)
            .map(|_| (0..step.degree).map(|_| next(&mut b)).collect())
            .collect();
        let halves: Vec<[Ext; 4]> = (0..step.halves())
            .map(|_| std::array::from_fn(|_| next(&mut b)))
            .collect();
        let gate = active.as_ref().filter(|_| k >= 1).map(|a| a[k]);
        let mut tk = match (gate, &state) {
            (Some(_), Some(s)) => WhirTranscript::from_squeezed_state(Clone::clone(s)),
            _ => t.clone(),
        };
        let mu = tk.sample_ext(&mut b);
        let mut rounds = Vec::with_capacity(step.parent);
        for e in &evals {
            for v in e {
                tk.absorb_ext(&mut b, *v);
            }
            rounds.push(tk.sample_ext(&mut b));
        }
        for h in &halves {
            for v in h {
                tk.absorb_ext(&mut b, *v);
            }
        }
        let c1 = tk.sample_ext(&mut b);
        let c2 = if every || step.draws_second_challenge() {
            Some(tk.sample_ext(&mut b))
        } else {
            None
        };
        let weights = emit_challenge_powers(&mut b, mu, 2 * step.relations.len());
        let mut claimed: Option<Ext> = None;
        for (j, &(a, _)) in step.relations.iter().enumerate() {
            let (p, q) = running[a];
            let with_p = match claimed {
                None => p,
                Some(acc) => b.emul_add(weights[2 * j], p, acc),
            };
            claimed = Some(b.emul_add(weights[2 * j + 1], q, with_p));
        }
        let residual = super::whir_poly::emit_sumcheck_rounds(
            &mut b,
            claimed.expect("a tree"),
            &evals,
            &rounds,
        );
        let eq_at = emit_eq_eval(&mut b, &padded[..step.parent], &rounds);
        let relation = emit_relation(&mut b, &weights, &step.relations, &halves);
        let expected = b.emul(eq_at, relation);
        match gate {
            Some(a) => {
                let diff = b.esub(expected, residual);
                let gated = b.emul_base(diff, a.as_felt());
                b.assert_eq_ext(gated, zero);
            }
            None => b.assert_eq_ext(expected, residual),
        }
        let fresh_point: Vec<Ext> = std::iter::once(c1)
            .chain(c2)
            .chain(rounds.iter().copied())
            .collect();
        let mut h = 0;
        for &(a, relation) in &step.relations {
            let (p, q) = match relation {
                Relation::Single => {
                    let [pl, ph, ql, qh] = halves[h];
                    (emit_line(&mut b, pl, ph, c1), emit_line(&mut b, ql, qh, c1))
                }
                Relation::Double => {
                    let c2 = c2.expect("c₂");
                    let [p0l, p0h, q0l, q0h] = halves[h];
                    let [p1l, p1h, q1l, q1h] = halves[h + 1];
                    let p0 = emit_line(&mut b, p0l, p0h, c1);
                    let p1 = emit_line(&mut b, p1l, p1h, c1);
                    let q0 = emit_line(&mut b, q0l, q0h, c1);
                    let q1 = emit_line(&mut b, q1l, q1h, c1);
                    (emit_line(&mut b, p0, p1, c2), emit_line(&mut b, q0, q1, c2))
                }
            };
            h += relation.halves();
            running[a] = match gate {
                Some(g) => (
                    b.select(g, running[a].0.as_cell(), p.as_cell()).0.as_ext(),
                    b.select(g, running[a].1.as_cell(), q.as_cell()).0.as_ext(),
                ),
                None => (p, q),
            };
            if k < live && heights[a] == step.parent + relation.layers() {
                let reached: Vec<Ext> = match relation {
                    Relation::Single => std::iter::once(c1).chain(rounds.iter().copied()).collect(),
                    Relation::Double => [c1, c2.expect("c₂")]
                        .into_iter()
                        .chain(rounds.iter().copied())
                        .collect(),
                };
                leaves[a] = Some((reached, running[a].0, running[a].1));
            }
        }
        // The continuing point, zero-padded: (c₁, c₂, ρ) when a tree went two layers, else (c₁, ρ).
        let cont: Vec<Ext> = if step.draws_second_challenge() {
            fresh_point
        } else {
            std::iter::once(c1).chain(rounds.iter().copied()).collect()
        };
        match gate {
            Some(g) => {
                let fresh = tk.squeezed_state().expect("a slot ends just after a draw");
                let old = state.take().expect("the carried state");
                state = Some(mux_squeezed_state(&mut b, g, &old, &fresh));
                for (x, f) in padded.iter_mut().zip(cont) {
                    *x = b.select(g, x.as_cell(), f.as_cell()).0.as_ext();
                }
            }
            None => {
                for (x, f) in padded.iter_mut().zip(cont) {
                    *x = f;
                }
                if mode == PbMode::Counted {
                    state = Some(tk.squeezed_state().expect("step 0 ends just after a draw"));
                }
                t = tk;
            }
        }
    }
    if let Some(s) = state {
        t = WhirTranscript::from_squeezed_state(s);
    }
    let exit = t
        .squeezed_state()
        .map_or((0, false), |s| (s.out_pos, s.buf.is_some()));
    let leaves: Vec<(Vec<Ext>, Ext, Ext)> = leaves
        .into_iter()
        .map(|l| l.expect("every tree reaches its input layer"))
        .collect();
    let s = t.sample_ext(&mut b);
    let combined = emit_combine_chunks(&mut b, &leaves[1..3], &[s]);
    let xi: Vec<Ext> = (0..PB_XI).map(|_| t.sample_ext(&mut b)).collect();
    for v in [leaves[0].1, leaves[0].2, combined.1, combined.2] {
        t.absorb_ext(&mut b, v);
    }
    let lambda = t.sample_ext(&mut b);
    let fin = t.state_digest(&mut b);
    for (pt, p, q) in leaves.iter().chain(std::iter::once(&combined)) {
        for x in pt {
            b.public(x.as_cell());
        }
        b.public(p.as_cell());
        b.public(q.as_cell());
    }
    b.public(s.as_cell());
    for x in &xi {
        b.public(x.as_cell());
    }
    b.public(lambda.as_cell());
    publish_digest(&mut b, fin);
    (compile(b.finish()), exit)
}

/// The host's publics in [`pb_program`]'s order.
fn pb_want(host: &PbHost) -> Vec<FEE> {
    let mut w = Vec::new();
    for c in host.inputs.iter().chain(std::iter::once(&host.combined)) {
        w.extend(c.point.iter().copied());
        w.push(c.p);
        w.push(c.q);
    }
    w.push(host.s);
    w.extend(host.xi.iter().copied());
    w.push(host.lambda);
    w
}

fn pb_run(program: &LfmProgram, arena: Vec<LfmWord>) -> (Vec<FEE>, [u8; 32]) {
    let w = run_program(program, &[arena]);
    let n = w.len() - 2;
    (
        w[..n]
            .iter()
            .map(|x| word_as_ext(x).expect("an ext public"))
            .collect(),
        digest_bytes(&w[n..]),
    )
}

/// ★ Route-2 parity gate (D-ROUTE2-PARITY-astra, option b): every live ladder step draws c₂ after
/// its halves. Two two-step schedules, `[3,3,3]` (closing step all one-layer: odd tallest tree) and
/// `[4,3,3]` (closing step mixed), trees 1 and 2 one table's two chunks. The counted program (step
/// 0 straight, slots 1..3 with one dead carry, E3's state MUX) matches the native verifier under
/// the same rule: every input point and p/q, the combined point and p̃/q̃, s′, ξ, λ and the state.
/// Both exit at byte 32 with the buffer present before s′. Refused: the even schedule's relation
/// descriptor for the odd statement (the count vector alone cannot tell them apart), and today's
/// rule (the unused c₂ skipped) disagrees on the first undrawn challenge. Rows: the odd tail's
/// increment of the rule, straight against straight, against `46 + 7 × (1 + T mod 2)`; the even
/// tail's is zero.
#[test]
fn route2_parity_every_step_draws_c2() {
    use super::route2_counts::{check_counts, ladder_counts, relation_vector};
    use multilinear::whir_chain::GkrLadder;
    under_lean(|_| {
        let odd = [3usize, 3, 3];
        let even = [4usize, 3, 3];
        let prove = |heights: &[usize], form: GkrLadder| {
            let trees = pb_trees(heights);
            let outputs = e2_outputs(&trees);
            let mut prover = e2_prefix();
            e2_absorb_outputs(&mut prover, &outputs);
            let refs: Vec<&[multilinear::gkr::FractionLayer<GoldilocksExtension>]> =
                trees.iter().map(|t| t.as_slice()).collect();
            let (proof, _) =
                multilinear::gkr_lockstep::prove(&refs, form, &mut prover).expect("prove");
            (proof, outputs)
        };
        let t_draws = 1 + PB_XI;
        let mut increments = Vec::new();
        for (name, heights) in [("odd [3,3,3]", &odd[..]), ("even [4,3,3]", &even[..])] {
            let (proof, outputs) = prove(heights, GkrLadder::DoubleC2);
            let host = pb_host(&proof, &outputs, heights, GkrLadder::DoubleC2).expect("host (b)");
            let want = pb_want(&host);
            let slots = pb_slots(heights, PbMode::Counted);
            let (program, exit) = pb_program(heights, PbMode::Counted);
            validate(&program).expect("admissible");
            let (got, state) = pb_run(&program, pb_arena(&proof, &outputs, &slots));
            assert_eq!(got, want, "{name}: points, p/q, combined, s′, ξ, λ");
            assert_eq!(state, host.state, "{name}: the state");
            assert_eq!(
                exit,
                (super::keccak_host::SQUEEZE_LEN, true),
                "{name}: byte 32, buffer present before s′"
            );
            // The straight program under (b) is the same verifier: same outputs.
            let straight = pb_slots(heights, PbMode::StraightEvery);
            let (p_every, _) = pb_program(heights, PbMode::StraightEvery);
            let (got_s, _) = pb_run(&p_every, pb_arena(&proof, &outputs, &straight));
            assert_eq!(got_s, want, "{name}: straight (b) is the same verifier");
            // Today's rule over a (b) proof: an odd tail disagrees from the first undrawn challenge.
            let (p_today, _) = pb_program(heights, PbMode::StraightToday);
            let today = execute(&p_today, &[pb_arena(&proof, &outputs, &straight)]);
            let skipped = heights.iter().max().copied().unwrap_or(0) % 2 == 1;
            if skipped {
                match today {
                    Err(e) => {
                        println!("R2 PARITY {name}: today's rule on a (b) proof refused: {e:?}")
                    }
                    Ok(x) => {
                        let w: Vec<LfmWord> = x.public_words.iter().map(|(_, w)| *w).collect();
                        let s_at = want.len() - 2 - PB_XI;
                        let s_today = word_as_ext(&w[s_at]).expect("s′");
                        assert_ne!(s_today, host.s, "{name}: skipping c₂ moves s′");
                        println!("R2 PARITY {name}: today's rule draws another s′");
                    }
                }
            }
            let inc = p_every.instrs.len() as i64 - p_today.instrs.len() as i64;
            increments.push(inc);
            println!(
                "R2 PARITY {name}: counted host-equal, exit {exit:?}; rule increment {inc} instrs (straight); counted program {} instrs",
                program.instrs.len()
            );
        }
        // The rows of the rule: the odd tail's increment, the even tail's zero.
        let model = 46 + 7 * (1 + (t_draws % 2)) as i64;
        println!(
            "R2 PARITY increments odd {} even {} (model odd {model}, even 0)",
            increments[0], increments[1]
        );
        assert_eq!(increments[1], 0, "the even tail draws c₂ under both rules");
        // The statement binding: both schedules have two steps (the count vector cannot tell
        // them apart); the relation descriptor can, and the even one is refused for the odd
        // statement.
        assert_eq!(
            ladder_counts(&odd, GkrLadder::Double),
            ladder_counts(&even, GkrLadder::Double)
        );
        let refused = check_counts(
            "relations",
            &relation_vector(&even, PB_CAP),
            &relation_vector(&odd, PB_CAP),
        )
        .expect_err("the even descriptor for the odd statement");
        println!("R2 PARITY descriptor swap refused: {refused}");
        // Increment model check last, so a mismatch reports every number above.
        assert_eq!(increments[0], model, "the odd tail's increment");
    });
}

// ---------------------------------------------------------------------------
// Route 2 (review R-ROUTE2-CHAIN M1): the composed data-shape chain with the
// data-shape member shares, through the leaf's own entry
// (`emit_stacked_verify_chains_gamma` with a `BoundedChain`), on a real host
// stacked proof at the default BLAKE3 format, against the native chain.
// ---------------------------------------------------------------------------

mod route2_chain {
    use multilinear::stacked_eval::{Claimed, StackedCommitment, StackedProof};
    use multilinear::stacking::StackedLayout;
    use multilinear::whir::Domain;
    use multilinear::whir_chain::ChainConfig;
    use multilinear::whir_commit::Commitment;

    use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

    use super::super::builder::{Ext, LfmBuilder};
    use super::super::compiler::{LfmProgram, compile};
    use super::super::edsl::WrapHash;
    use super::super::executor::execute;
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::super::instr::Instr;
    use super::super::route2_open::{
        self as r2, DeadCells, DeadKind, DeadSlot, EnvelopeSlot, ShareMutation, Site,
    };
    use super::super::whir_block::stage_marks;
    use super::super::whir_chain::ChainRoundWires;
    use super::super::whir_chain::{ChainShape, RoundStorage, byte_digest_words, push_round_words};
    use super::super::whir_stacked::{
        BoundedChain, OodWires, StackedChainWires, bounded_debug, emit_stacked_verify_chains_gamma,
    };
    use super::super::whir_transcript::WhirTranscript;
    use super::super::word::{LfmWord, base_word, ext_word, word_as_ext};
    use super::HostTranscript;

    type F = GoldilocksField;
    type E = GoldilocksExtension;

    fn fee(v: u64) -> FEE {
        FEE::new([
            FE::from(v.wrapping_mul(6364136223846793005) >> 11),
            FE::from(v ^ 0xA5A5),
            FE::from(v.wrapping_add(7)),
        ])
    }

    struct Fx {
        cfg: ChainConfig,
        layout: StackedLayout,
        widths: Vec<usize>,
        heights: Vec<usize>,
        r: Vec<FEE>,
        values: Vec<FEE>,
        roots: Vec<Commitment>,
        proof: StackedProof<F, E>,
        domain: Domain<F>,
        shape: ChainShape,
        point: Vec<FEE>,
        answers: Vec<FEE>,
    }

    /// Members (table-like, height-descending): one column at `h − 1`, `t − 1` members of two
    /// columns at `h − 1` (each across a polynomial boundary), one at `h − 2`, two at `h − 4`,
    /// and one one-row member of three columns (height 0):
    /// `t` polynomials of `2^h`, every member in at most two pieces.
    fn fixture(h: usize, t: usize) -> Fx {
        let mut members: Vec<(usize, usize)> = vec![(1, h - 1)];
        members.extend(std::iter::repeat_n((2, h - 1), t - 1));
        // A one-row member (height 0), as real P groups carry.
        members.extend([(1, h - 2), (2, h - 4), (3, 0)]);
        let heights: Vec<usize> = members
            .iter()
            .flat_map(|&(w, n)| std::iter::repeat_n(n, w))
            .collect();
        let cfg = crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)]);
        let layout = StackedLayout::build(&heights, h).expect("the layout packs");
        assert_eq!(
            layout.num_polys(),
            t,
            "({h},{t}): the fixture's polynomials"
        );
        let columns: Vec<multilinear::mle::Mle<F>> = heights
            .iter()
            .enumerate()
            .map(|(c, &n)| super::chain::pseudo_mle(n, 17 + 13 * c as u64))
            .collect();
        let borrowed = multilinear::stacking::borrow(&columns);
        let r: Vec<FEE> = (0..h).map(|i| fee(0x5eed + 31 * i as u64)).collect();
        let points: Vec<Vec<FEE>> = heights.iter().map(|&n| r[..n].to_vec()).collect();
        let values: Vec<FEE> = columns
            .iter()
            .zip(&points)
            .map(|(c, p)| c.evaluate_in::<E>(p).expect("a column takes its own point"))
            .collect();
        let stacked = StackedCommitment::<F>::commit(layout.clone(), &borrowed, None, &cfg)
            .expect("the group commits");
        let z0 = fee(0x0bad_5eed);
        let (claims, _) =
            multilinear::stacked_eval::ood_claims::<F, E, _>(&layout, &borrowed, None, &z0)
                .expect("the answers");
        let proof = multilinear::stacked_eval::prove_mapped_ood::<F, E, _, _>(
            &stacked,
            &borrowed,
            None,
            &Claimed::PerColumn(&points),
            &values,
            Some(&claims),
            &cfg,
            &mut HostTranscript::new(&[]),
        )
        .expect("the group proves");
        Fx {
            shape: ChainShape::for_hash(&cfg, h, WrapHash::Blake3),
            cfg,
            layout,
            widths: members.iter().map(|m| m.0).collect(),
            heights,
            r,
            values,
            roots: stacked.roots(),
            proof,
            domain: stacked.domain().clone(),
            point: multilinear::whir_chain::ood_point(&claims.z0, h),
            answers: claims.answers.clone(),
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Mode {
        Native,
        /// The differential; `true`: its five pairs published instead of asserted.
        Differential(bool),
        Replace,
    }

    /// Junk dead cells: none, the non-asserted ones, or every one.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Junk {
        None,
        Free,
        All,
    }

    const JUNK_MAX: u32 = 1 << 19;

    /// Arena 0: r, the values, the run's roots, its final value and rounds, the answers' point
    /// and the answers; arena 1 (junk modes): the dead cells. Publishes (pairs,) γ and the
    /// next draw. Returns the program and the dead cells' kinds.
    fn program(
        fx: &Fx,
        mode: Mode,
        junk: Junk,
        share: ShareMutation,
    ) -> (LfmProgram, Vec<DeadKind>) {
        program_row(fx, mode, junk, share, r2::DataRowMutation::Honest)
    }

    /// [`program`] with the closing's data-row mutant `row`.
    fn program_row(
        fx: &Fx,
        mode: Mode,
        junk: Junk,
        share: ShareMutation,
        row: r2::DataRowMutation,
    ) -> (LfmProgram, Vec<DeadKind>) {
        let h = fx.layout.n_stack();
        let t = fx.layout.num_polys();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let runs = fx.shape.chains(t);
        assert_eq!(runs.len(), 1, "one run");
        let run_shape = if t > 1 {
            fx.shape.run(t)
        } else {
            fx.shape.clone()
        };
        let dw = fx.shape.digest_words;
        let nroots = dw * fx.roots.len();
        // The answers' point at the widest height (z0^(2^q), q < 27: the data-shape entry's);
        // the native chain reads its first h.
        let total =
            h + fx.values.len() + nroots + 1 + RoundStorage::words(&run_shape) as usize + 27 + t;
        let arena = b.declare_arena(total as u32);
        let junk_arena = (junk != Junk::None).then(|| b.declare_arena(JUNK_MAX));
        let word = |b: &mut LfmBuilder, at: &mut u32| {
            let c = b.hint_word(arena, *at);
            *at += 1;
            c
        };
        let mut at = 0u32;
        let r: Vec<Ext> = (0..h).map(|_| word(&mut b, &mut at).as_ext()).collect();
        let values: Vec<Ext> = fx
            .values
            .iter()
            .map(|_| word(&mut b, &mut at).as_ext())
            .collect();
        let roots: Vec<_> = (0..nroots).map(|_| word(&mut b, &mut at)).collect();
        let final_value = word(&mut b, &mut at).as_ext();
        let storage = RoundStorage::hint(&mut b, arena, at, &run_shape);
        at += RoundStorage::words(&run_shape);
        let point: Vec<Ext> = (0..27).map(|_| word(&mut b, &mut at).as_ext()).collect();
        let point: &[Ext] = if mode == Mode::Native {
            &point[..h]
        } else {
            &point
        };
        let answers: Vec<Ext> = (0..t).map(|_| word(&mut b, &mut at).as_ext()).collect();
        let openings = storage.openings();
        let rounds = storage.wires(&openings.0, &openings.1);
        let chains = [StackedChainWires {
            rounds: &rounds,
            roots: &roots,
            final_value,
        }];
        let points: Vec<&[Ext]> = fx.heights.iter().map(|&n| &r[..n]).collect();
        let bc = (mode != Mode::Native).then(|| BoundedChain {
            cases: (21..=27)
                .map(|x| (x, r2::chain_case(&fx.cfg, x, 1)))
                .collect(),
            differential: mode != Mode::Replace,
            members: fx.widths.clone(),
            row_point: None,
            stream: None,
            ord_bits: 8,
            share,
            dead: std::cell::RefCell::new(match junk_arena {
                None => DeadCells::Zero(None),
                Some(arena) => DeadCells::Hinted {
                    arena,
                    at: 0,
                    kinds: Vec::new(),
                    slots: Vec::new(),
                    asserted: junk == Junk::All,
                },
            }),
            opening: None,
            member_cells: None,
            data_row: row,
            answer_slots: None,
            wires: std::cell::RefCell::new(None),
        });
        bounded_debug::set(mode == Mode::Differential(true));
        let mut tr = WhirTranscript::for_builder(&mut b);
        let gamma = emit_stacked_verify_chains_gamma(
            &mut b,
            &mut tr,
            &fx.layout,
            &chains,
            &points,
            &values,
            Some(OodWires {
                point,
                answers: &answers,
            }),
            &fx.shape,
            &fx.domain,
            None,
            None,
            bc.as_ref(),
        );
        bounded_debug::set(false);
        b.public(gamma.as_cell());
        let next = tr.sample_ext(&mut b);
        b.public(next.as_cell());
        let kinds = match bc.map(|bc| bc.dead.into_inner()) {
            Some(DeadCells::Hinted { kinds, .. }) => kinds,
            _ => Vec::new(),
        };
        (compile(b.finish()), kinds)
    }

    fn arenas(fx: &Fx, kinds: &[DeadKind], tamper: Option<usize>) -> Vec<Vec<LfmWord>> {
        let mut words: Vec<LfmWord> = fx.r.iter().map(ext_word).collect();
        words.extend(fx.values.iter().map(ext_word));
        for root in &fx.roots {
            words.extend(byte_digest_words(root));
        }
        let t = fx.layout.num_polys();
        let run_shape = if t > 1 {
            fx.shape.run(t)
        } else {
            fx.shape.clone()
        };
        let chain = &fx.proof.polys[0];
        words.push(ext_word(&chain.final_value));
        let rounds_at = words.len();
        push_round_words(&mut words, &run_shape, chain);
        let mut z = fx.point[0];
        for _ in 0..27 {
            words.push(ext_word(&z));
            z = z * z;
        }
        words.extend(fx.answers.iter().map(ext_word));
        if let Some(k) = tamper {
            words[rounds_at + k][0] += FE::one();
        }
        let mut out = vec![words];
        if !kinds.is_empty() {
            let mut junk: Vec<LfmWord> = kinds
                .iter()
                .enumerate()
                .map(|(i, k)| {
                    let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD00D;
                    match k {
                        DeadKind::Felt => base_word(FE::from(x >> 3)),
                        DeadKind::Ext => ext_word(&fee(x)),
                        DeadKind::Word => {
                            core::array::from_fn(|l| FE::from((x >> (8 * l)) & 0xFFFF_FFFF))
                        }
                    }
                })
                .collect();
            junk.resize(JUNK_MAX as usize, base_word(FE::zero()));
            out.push(junk);
        } else if out.len() == 1 {
            // no junk arena declared
        }
        out
    }

    fn publics(p: &LfmProgram, arenas: &[Vec<LfmWord>]) -> Result<Vec<FEE>, String> {
        let exec = execute(p, arenas).map_err(|e| format!("{e:?}"))?;
        Ok(exec
            .public_words
            .iter()
            .map(|(_, w)| word_as_ext(w).expect("an extension"))
            .collect())
    }

    fn check(h: usize, t: usize) {
        let fx = fixture(h, t);
        let case = r2::chain_case(&fx.cfg, h, 1);
        println!(
            "R2CHAIN ({h},{t}): schedule {:?} final_at {:?} optional site {:?}",
            case.schedule,
            case.final_at,
            case.site_round(Site::Optional)
        );
        let (native, _) = program(&fx, Mode::Native, Junk::None, ShareMutation::Honest);
        let want = publics(&native, &arenas(&fx, &[], None)).expect("native executes");
        // The differential's five pairs, published.
        let (dbg, _) = program(
            &fx,
            Mode::Differential(true),
            Junk::None,
            ShareMutation::Honest,
        );
        let got = publics(&dbg, &arenas(&fx, &[], None)).expect("the debug differential executes");
        let names = ["claim", "gamma'", "weight", "final value", "next draw"];
        let mut differ = Vec::new();
        for (k, name) in names.iter().enumerate() {
            if got[2 * k] != got[2 * k + 1] {
                differ.push(*name);
            }
        }
        println!("R2CHAIN ({h},{t}): differential pairs differing: {differ:?}");
        assert!(
            differ.is_empty(),
            "({h},{t}): {differ:?} differ from native"
        );
        assert_eq!(&got[10..], &want[..], "({h},{t}): gamma and the next draw");
        let (diff, _) = program(
            &fx,
            Mode::Differential(false),
            Junk::None,
            ShareMutation::Honest,
        );
        assert_eq!(
            publics(&diff, &arenas(&fx, &[], None)).expect("the differential executes"),
            want
        );
        let (rep, _) = program(&fx, Mode::Replace, Junk::None, ShareMutation::Honest);
        assert_eq!(
            publics(&rep, &arenas(&fx, &[], None)).expect("replace executes"),
            want
        );
        // Junk in every dead slot but the asserted-zero ones changes nothing.
        let (repj, kinds) = program(&fx, Mode::Replace, Junk::Free, ShareMutation::Honest);
        assert_eq!(
            publics(&repj, &arenas(&fx, &kinds, None)).expect("replace with junk executes"),
            want,
            "({h},{t}): junk in the free dead slots"
        );
        println!(
            "R2CHAIN ({h},{t}): {} free dead cells of junk: equal",
            kinds.len()
        );
        // Junk in an asserted-zero dead slot (dead index or tail messages) is refused.
        let (repa, kinds_a) = program(&fx, Mode::Replace, Junk::All, ShareMutation::Honest);
        if kinds_a.len() > kinds.len() {
            assert!(
                publics(&repa, &arenas(&fx, &kinds_a, None)).is_err(),
                "({h},{t}): junk in an asserted-zero slot is refused"
            );
        }
        // A live chain word (round 0's first sumcheck coefficient) and the share mutant refused.
        assert!(
            publics(&rep, &arenas(&fx, &[], Some(0))).is_err(),
            "({h},{t}): a live word"
        );
        // Review R-ROUTE2-H1-CLOSING L1: eq(z, data)'s factors past h not forced to one: refused
        // below h 27 (each such factor is 1 - z0^(2^q)), the native result at 27.
        let (equ, _) = program_row(
            &fx,
            Mode::Replace,
            Junk::None,
            ShareMutation::Honest,
            r2::DataRowMutation::EqUngated,
        );
        let equ = publics(&equ, &arenas(&fx, &[], None));
        if h < 27 {
            assert!(equ.is_err(), "({h},{t}): EqUngated refused below 27");
        } else {
            assert_eq!(equ.expect("EqUngated at 27"), want, "({h},{t})");
        }
        println!("R2CHAIN ({h},{t}): EqUngated as expected");
        let (ord, _) = program(&fx, Mode::Replace, Junk::None, ShareMutation::OrdinalZero);
        assert!(
            publics(&ord, &arenas(&fx, &[], None)).is_err(),
            "({h},{t}): OrdinalZero"
        );
        // Review R-ROUTE2-SHARES M1: the wrong one-row fix (table at lo = 1, floor dropped) is
        // refused only where the one-row member's top coordinate is live (a 27-variable stack);
        // below it reads a pad zero and executes the native result.
        let (lo1, _) = program(&fx, Mode::Replace, Junk::None, ShareMutation::LoOneNoFloor);
        let lo1 = publics(&lo1, &arenas(&fx, &[], None));
        if h == 27 {
            assert!(lo1.is_err(), "({h},{t}): LoOneNoFloor refused at h 27");
        } else {
            assert_eq!(lo1.expect("LoOneNoFloor below h 27"), want, "({h},{t})");
        }
        println!("R2CHAIN ({h},{t}): LoOneNoFloor as expected");
        // Review R-ROUTE2-SHARES L1: the one-row member dropped, or given height one: refused.
        for m in [
            ShareMutation::DropHeightZero,
            ShareMutation::HeightZeroAsOne,
        ] {
            let (p, _) = program(&fx, Mode::Replace, Junk::None, m);
            assert!(
                publics(&p, &arenas(&fx, &[], None)).is_err(),
                "({h},{t}): {m:?}"
            );
        }
    }

    /// Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): the F envelope (21..=27, 1..=4) at
    /// the fixture's config, and the fixture's run placed in it.
    fn envelope(fx: &Fx) -> (Arc<r2::EnvelopeLayout>, Arc<r2::EnvelopeLayout>) {
        let cases: Vec<_> = (21..=27)
            .map(|x| (x, r2::chain_case(&fx.cfg, x, 1)))
            .collect();
        let env = r2::envelope_of(
            &|x| ChainShape::for_hash(&fx.cfg, x, WrapHash::Blake3),
            &cases,
            1..=4,
        )
        .expect("the envelope");
        let run = r2::run_shape_at(&fx.shape, fx.layout.num_polys());
        let at = r2::envelope_layout(&run, &cases).expect("the run's layout");
        (env, at)
    }

    /// An instruction range in a canonical form: each non-constant instruction's variant (its ALU
    /// op; a hint's arena and offset from the range's first hint), its reads (a constant by value,
    /// a cell written in the range by its order, any other by first appearance) and its writes.
    fn canon(instrs: &[Instr], range: std::ops::Range<usize>) -> Vec<String> {
        let mut consts = HashMap::new();
        for i in instrs {
            if let Instr::Const { out, value, .. } = i {
                consts.insert(*out, format!("{value:?}"));
            }
        }
        let mut inner: HashMap<_, usize> = HashMap::new();
        let mut outer: HashMap<_, usize> = HashMap::new();
        let first_hint = instrs[range.clone()].iter().find_map(|i| match i {
            Instr::Hint { index, .. } => Some(*index),
            _ => None,
        });
        let mut out = Vec::new();
        for i in &instrs[range] {
            if matches!(i, Instr::Const { .. }) {
                continue;
            }
            let reads: Vec<String> = i
                .reads()
                .iter()
                .map(|a| {
                    if let Some(v) = consts.get(a) {
                        format!("c{v}")
                    } else if let Some(n) = inner.get(a) {
                        format!("i{n}")
                    } else {
                        let k = outer.len();
                        format!("x{}", *outer.entry(*a).or_insert(k))
                    }
                })
                .collect();
            let writes: Vec<String> = i
                .writes()
                .iter()
                .map(|a| {
                    let k = inner.len();
                    format!("i{}", *inner.entry(*a).or_insert(k))
                })
                .collect();
            let tag = match i {
                Instr::BaseAlu { op, .. } => format!("BaseAlu {op:?}"),
                Instr::ExtAlu { op, .. } => format!("ExtAlu {op:?}"),
                Instr::Hint { arena, index, .. } => {
                    format!("Hint {arena:?} +{}", index - first_hint.unwrap_or(0))
                }
                other => {
                    let d = format!("{other:?}");
                    d.split([' ', '{', '(']).next().unwrap_or("").to_string()
                }
            };
            out.push(format!("{tag} r{reads:?} w{writes:?}"));
        }
        out
    }

    /// The replacing mode with the chain hinted at the envelope (no native hint, no final-value
    /// word): arena 0 = r, the values, the run's roots, the envelope words, the answers' point and
    /// the answers. Returns the program and the canonical envelope-hint, chain-setup and chain
    /// ranges.
    fn program_env(fx: &Fx) -> (LfmProgram, [Vec<String>; 3]) {
        let h = fx.layout.n_stack();
        let t = fx.layout.num_polys();
        let (env, _) = envelope(fx);
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let dw = fx.shape.digest_words;
        let nroots = dw * fx.roots.len();
        let total = h + fx.values.len() + nroots + env.words() + 27 + t;
        let arena = b.declare_arena(total as u32);
        let word = |b: &mut LfmBuilder, at: &mut u32| {
            let c = b.hint_word(arena, *at);
            *at += 1;
            c
        };
        let mut at = 0u32;
        let r: Vec<Ext> = (0..h).map(|_| word(&mut b, &mut at).as_ext()).collect();
        let values: Vec<Ext> = fx
            .values
            .iter()
            .map(|_| word(&mut b, &mut at).as_ext())
            .collect();
        let roots: Vec<_> = (0..nroots).map(|_| word(&mut b, &mut at)).collect();
        let _ = stage_marks::take();
        let hint_start = b.emitted();
        let wires = r2::hint_envelope(&mut b, arena, &mut at, &env);
        let hint_end = b.emitted();
        let point: Vec<Ext> = (0..27).map(|_| word(&mut b, &mut at).as_ext()).collect();
        let answers: Vec<Ext> = (0..t).map(|_| word(&mut b, &mut at).as_ext()).collect();
        let final_value = b.ext_const(&FEE::zero());
        let rounds: Vec<ChainRoundWires<'_>> = Vec::new();
        let chains = [StackedChainWires {
            rounds: &rounds,
            roots: &roots,
            final_value,
        }];
        let points: Vec<&[Ext]> = fx.heights.iter().map(|&n| &r[..n]).collect();
        let bc = BoundedChain {
            cases: (21..=27)
                .map(|x| (x, r2::chain_case(&fx.cfg, x, 1)))
                .collect(),
            differential: false,
            members: fx.widths.clone(),
            row_point: None,
            stream: None,
            ord_bits: 8,
            share: ShareMutation::Honest,
            dead: std::cell::RefCell::new(DeadCells::Zero(None)),
            opening: None,
            member_cells: None,
            data_row: r2::DataRowMutation::Honest,
            answer_slots: None,
            wires: std::cell::RefCell::new(Some(wires)),
        };
        let mut tr = WhirTranscript::for_builder(&mut b);
        let gamma = emit_stacked_verify_chains_gamma(
            &mut b,
            &mut tr,
            &fx.layout,
            &chains,
            &points,
            &values,
            Some(OodWires {
                point: &point,
                answers: &answers,
            }),
            &fx.shape,
            &fx.domain,
            None,
            None,
            Some(&bc),
        );
        b.public(gamma.as_cell());
        let next = tr.sample_ext(&mut b);
        b.public(next.as_cell());
        let marks: HashMap<&str, usize> = stage_marks::take().into_iter().collect();
        let instrs = b.instrs().to_vec();
        let sections = [
            canon(&instrs, hint_start..hint_end),
            canon(&instrs, marks["r2-env-setup"]..marks["r2-env-setup-end"]),
            canon(&instrs, marks["r2-env-chain"]..marks["r2-env-chain-end"]),
        ];
        (compile(b.finish()), sections)
    }

    /// [`program_env`]'s arena: the run's native round words placed by the packer
    /// ([`r2::push_envelope_chain`]); junk of each cell's kind in every class (b) cell whose slot
    /// `junk` takes; lane 0 of the first `set_a` cell set to one (`None` when the run has none);
    /// `tamper`: the envelope word holding native word 0 (round 0's first sumcheck coefficient)
    /// changed.
    fn arenas_env(
        fx: &Fx,
        junk: &dyn Fn(DeadSlot, usize) -> bool,
        set_a: Option<DeadSlot>,
        tamper: Option<usize>,
    ) -> Option<Vec<Vec<LfmWord>>> {
        let mut words: Vec<LfmWord> = fx.r.iter().map(ext_word).collect();
        words.extend(fx.values.iter().map(ext_word));
        for root in &fx.roots {
            words.extend(byte_digest_words(root));
        }
        let (_, at) = envelope(fx);
        let run = r2::run_shape_at(&fx.shape, fx.layout.num_polys());
        let mut native = Vec::new();
        push_round_words(&mut native, &run, &fx.proof.polys[0]);
        let start = words.len();
        r2::push_envelope_chain(&mut words, &native, &at).expect("the packer");
        for (k, slot) in at.slots.iter().enumerate() {
            if let EnvelopeSlot::Dead(d, kind) = *slot
                && !d.asserted()
                && junk(d, k)
            {
                words[start + k] = r2::dead_junk(kind, k as u64);
            }
        }
        if let Some(a) = set_a {
            let k = at
                .slots
                .iter()
                .position(|s| matches!(s, EnvelopeSlot::Dead(d, _) if *d == a))?;
            words[start + k][0] += FE::one();
        }
        // A live envelope word changed: lane 0's low bit flipped (a felt, an extension or a digest
        // word stays one of its kind).
        if let Some(k) = tamper {
            use math::field::traits::IsPrimeField;
            assert!(
                matches!(at.slots[k], EnvelopeSlot::Native(_)),
                "a live word"
            );
            let x =
                crate::tables::types::GoldilocksField::canonical(words[start + k][0].value()) ^ 1;
            words[start + k][0] = FE::from(x);
        }
        let mut z = fx.point[0];
        for _ in 0..27 {
            words.push(ext_word(&z));
            z = z * z;
        }
        words.extend(fx.answers.iter().map(ext_word));
        Some(vec![words])
    }

    /// ★ The envelope chain at `(h, t)`: executes the native result; junk in EVERY class (b) cell
    /// at once and in each of the six categories alone changes nothing (a category the shape has
    /// no cell of is reported); a nonzero class (a) cell (a dead index message, a dead tail
    /// message) is refused where the shape has one; a live word is refused. Returns the canonical
    /// ranges.
    fn check_env(h: usize, t: usize) -> [Vec<String>; 3] {
        let fx = fixture(h, t);
        let (native, _) = program(&fx, Mode::Native, Junk::None, ShareMutation::Honest);
        let want = publics(&native, &arenas(&fx, &[], None)).expect("native executes");
        let (p, sections) = program_env(&fx);
        let run = |a: Option<Vec<Vec<LfmWord>>>| publics(&p, &a.expect("an arena"));
        assert_eq!(
            run(arenas_env(&fx, &|_, _| false, None, None)).expect("the envelope executes"),
            want,
            "({h},{t}): the envelope chain"
        );
        assert_eq!(
            run(arenas_env(&fx, &|_, _| true, None, None)).expect("junk in every (b) cell"),
            want,
            "({h},{t}): junk in every class (b) cell"
        );
        let (_, at) = envelope(&fx);
        for cat in DeadSlot::FREE {
            let cells: Vec<usize> = at
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| matches!(s, EnvelopeSlot::Dead(d, _) if *d == cat))
                .map(|(k, _)| k)
                .collect();
            let n = cells.len();
            if n == 0 {
                println!("R2ENV ({h},{t}): no {cat:?} cell (vacuous here)");
                continue;
            }
            assert_eq!(
                run(arenas_env(&fx, &|d, _| d == cat, None, None)).expect("junk in one category"),
                want,
                "({h},{t}): junk in {cat:?}"
            );
            // One cell alone: the category's first and its last.
            for one in [cells[0], cells[n - 1]] {
                assert_eq!(
                    run(arenas_env(&fx, &|_, k| k == one, None, None)).expect("junk in one cell"),
                    want,
                    "({h},{t}): junk in {cat:?} cell {one}"
                );
            }
            println!(
                "R2ENV ({h},{t}): junk in {n} {cat:?} cells, and in its first and last alone: equal"
            );
        }
        for a in [DeadSlot::IndexMessage, DeadSlot::TailMessage] {
            match arenas_env(&fx, &|_, _| false, Some(a), None) {
                None => println!("R2ENV ({h},{t}): no {a:?} cell"),
                Some(arena) => {
                    assert!(publics(&p, &arena).is_err(), "({h},{t}): a nonzero {a:?}");
                    println!("R2ENV ({h},{t}): a nonzero {a:?} cell refused");
                }
            }
        }
        // Review R-ROUTE2-PACKER B: the first and the last LIVE word of every field (site and
        // field of the canonical order) changed: each refused.
        let labels = at.template.cell_labels();
        assert_eq!(labels.len(), at.slots.len(), "one label a cell");
        let mut fields: Vec<(&str, &str)> = Vec::new();
        for l in &labels {
            if !fields.contains(l) {
                fields.push(*l);
            }
        }
        let mut tampered = 0usize;
        for field in fields {
            let live: Vec<usize> = (0..at.slots.len())
                .filter(|&k| labels[k] == field && matches!(at.slots[k], EnvelopeSlot::Native(_)))
                .collect();
            let (Some(&first), Some(&last)) = (live.first(), live.last()) else {
                continue;
            };
            for k in [first, last] {
                assert!(
                    run(arenas_env(&fx, &|_, _| false, None, Some(k))).is_err(),
                    "({h},{t}): live word {k} of {field:?} changed"
                );
                tampered += 1;
            }
        }
        println!("R2ENV ({h},{t}): {tampered} live words (first and last of each field) refused");
        sections
    }

    /// ★ Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): three statements of one F
    /// envelope at `(21,1)`, `(22,2)`, `(23,1)`: each executes its native result from the packed
    /// envelope (junk, class (a) and live-word arms in [`check_env`]), and the envelope's hint
    /// range, the chain's setup and the composed chain are ONE instruction stream (canonical form:
    /// constants by value, cells by order); the envelope's arena length is the class constant.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_envelope_chain_is_one_instruction_stream_across_shapes() {
        let a = check_env(21, 1);
        for (h, t) in [(22, 2), (23, 1)] {
            let b = check_env(h, t);
            for (k, name) in ["envelope hints", "chain setup", "chain"]
                .iter()
                .enumerate()
            {
                assert_eq!(a[k].len(), b[k].len(), "{name}: (21,1) vs ({h},{t}) length");
                let first = a[k].iter().zip(&b[k]).position(|(x, y)| x != y);
                assert_eq!(first, None, "{name}: (21,1) vs ({h},{t}) first difference");
                println!(
                    "R2ENV {name}: (21,1) and ({h},{t}) one stream of {} instructions",
                    a[k].len()
                );
            }
        }
    }

    /// Box CPU only (memory): [`check_env`] at the larger heights, (27, 4) against (24, 3).
    #[test]
    #[ignore]
    fn the_envelope_chain_is_one_instruction_stream_at_larger_heights() {
        let a = check_env(27, 4);
        for (h, t) in [(24, 3), (25, 4), (26, 1)] {
            let b = check_env(h, t);
            assert_eq!(a, b, "(27,4) vs ({h},{t})");
            println!("R2ENV (27,4) and ({h},{t}): one stream");
        }
    }

    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_composed_chain_with_data_shape_shares_is_native_at_21_1() {
        check(21, 1);
    }

    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_composed_chain_with_data_shape_shares_is_native_at_22_2() {
        check(22, 2);
    }

    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_composed_chain_with_data_shape_shares_is_native_at_23_1() {
        check(23, 1);
    }

    /// Box CPU only (memory).
    #[test]
    #[ignore]
    fn the_composed_chain_with_data_shape_shares_is_native_at_larger_heights() {
        for (h, t) in [(24, 3), (25, 4), (26, 1), (27, 4)] {
            check(h, t);
        }
    }
}
