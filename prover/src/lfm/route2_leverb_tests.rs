//! Route-2 cost lever B (the mixed {3, 5} ladder round): the checks that isolate the round's
//! interpolation from its hash, the replay's continuation after a round, the 1,024-byte chunk
//! boundary, and the row probe (kept here because it reads the builder's emission).

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;

use super::builder::{Bit, Ext, Felt, LfmBuilder};
use super::compiler::{LfmProgram, NUM_CHIPS, chip_rows_of, compile};
use super::edsl::WrapHash;
use super::executor::execute;
use super::route2_sponge::TwoCaseMutation;
use super::whir_poly::{MixedRoundMutation, emit_sumcheck_round, emit_sumcheck_round_3_or_5};
use super::whir_transcript::WhirTranscript;
use super::word::{LfmWord, base_word, ext_word, word_as_ext};
use crate::tables::types::{FE, FEE, GoldilocksExtension};

type Host = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;

fn builder() -> LfmBuilder {
    LfmBuilder::new()
        .with_wrap_hash(WrapHash::Blake3)
        .with_b3_lean(true)
}

fn ext_from(seed: u64) -> FEE {
    FEE::new([
        FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A5A),
        FE::from(seed.wrapping_add(0x1234_5678)),
        FE::from(seed.wrapping_mul(31).wrapping_add(7)),
    ])
}

fn publics(program: &LfmProgram, arena: Vec<LfmWord>) -> Result<Vec<LfmWord>, String> {
    execute(program, &[arena])
        .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
        .map_err(|e| format!("{e:?}"))
}

fn digest_bytes(words: &[LfmWord]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (w, word) in words.iter().enumerate() {
        for (h, lane) in word.iter().enumerate() {
            let v = u32::try_from(lane.canonical()).expect("a digest lane is a u32");
            out[4 * (4 * w + h)..4 * (4 * w + h) + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

// ---------------- the interpolation alone ----------------

/// Native: the value at `x` of the polynomial through `(0, ys[0]), …, (d, ys[d])` (Lagrange).
fn lagrange(ys: &[FEE], x: &FEE) -> FEE {
    let mut acc = FEE::zero();
    for (i, yi) in ys.iter().enumerate() {
        let xi = FEE::from(i as u64);
        let mut term = *yi;
        for j in 0..ys.len() {
            if j != i {
                let xj = FEE::from(j as u64);
                let den = (&xi - &xj).inv().expect("distinct nodes");
                term = term * (x - &xj) * den;
            }
        }
        acc += term;
    }
    acc
}

/// Arena `[five, claim, g(1)..g(5), r]`, `g(r)` published.
fn newton_program(mutation: MixedRoundMutation) -> LfmProgram {
    let mut b = builder();
    let a = b.declare_arena(8);
    let five = b.hint_felt(a, 0);
    let ext = |b: &mut LfmBuilder, i: u32| Ext(b.hint_felt(a, i).addr());
    let claim = ext(&mut b, 1);
    let evals: Vec<Ext> = (2..7).map(|i| ext(&mut b, i)).collect();
    let r = ext(&mut b, 7);
    let g = emit_sumcheck_round_3_or_5(&mut b, claim, &evals, r, five, mutation);
    b.public(g.as_cell());
    compile(b.finish())
}

/// ★ The shared Newton nest against native Lagrange interpolation, claim and challenge held fixed
/// (no hash involved): degree 3 (the 4th / 5th wires zero) and degree 5, challenges at every node
/// `0..5` and at two points outside. Each mutant executes and gives another value at some
/// challenge: `CubicReadsHigh` and `WrongDegree` on both degrees, `QuinticIgnoresV4` /
/// `QuinticIgnoresV5` on degree 5.
#[test]
fn the_mixed_interpolation_is_native_lagrange_at_both_degrees() {
    let honest = newton_program(MixedRoundMutation::Honest);
    let claim = ext_from(3);
    let challenges: Vec<FEE> = (0..6u64)
        .map(FEE::from)
        .chain([ext_from(101), ext_from(202)])
        .collect();
    let arena = |degree: usize, r: &FEE| -> Vec<LfmWord> {
        let mut a = vec![base_word(FE::from(u64::from(degree == 5)))];
        a.push(ext_word(&claim));
        for j in 0..5 {
            let v = if j < degree {
                ext_from(10 + j as u64)
            } else {
                FEE::zero()
            };
            a.push(ext_word(&v));
        }
        a.push(ext_word(r));
        a
    };
    let native = |degree: usize, r: &FEE| -> FEE {
        let evals: Vec<FEE> = (0..degree).map(|j| ext_from(10 + j as u64)).collect();
        let mut ys = vec![&claim - &evals[0]];
        ys.extend(evals);
        lagrange(&ys, r)
    };
    let value = |p: &LfmProgram, degree: usize, r: &FEE| -> Result<FEE, String> {
        let w = publics(p, arena(degree, r))?;
        Ok(word_as_ext(&w[0]).expect("ext"))
    };
    for degree in [3, 5] {
        for r in &challenges {
            assert_eq!(
                value(&honest, degree, r).expect("honest"),
                native(degree, r),
                "degree {degree}"
            );
        }
    }
    for (mutation, degrees) in [
        (MixedRoundMutation::CubicReadsHigh, &[3usize][..]),
        (MixedRoundMutation::WrongDegree, &[3, 5][..]),
        (MixedRoundMutation::QuinticIgnoresV4, &[5][..]),
        (MixedRoundMutation::QuinticIgnoresV5, &[5][..]),
    ] {
        let m = newton_program(mutation);
        for &degree in degrees {
            let moved = challenges
                .iter()
                .filter(|r| value(&m, degree, r).expect("mutant executes") != native(degree, r))
                .count();
            assert!(
                moved > 0,
                "{mutation:?} at degree {degree} is native everywhere"
            );
        }
    }
}

// ---------------- the replay after a round ----------------

/// Arena `[five, g(1)..g(5), x]`. The transcript enters a round as the ladder does (a draw `μ`
/// leaves the 32-byte reversed digest pending and a buffer at cursor 16), absorbs the round as a
/// two-case tail, draws `ρ`, then publishes `ρ`, the state, a draw with no absorb, and a draw
/// after absorbing `x`.
fn replay_program(prefix: &[u8], mutation: TwoCaseMutation) -> LfmProgram {
    let mut b = builder();
    let a = b.declare_arena(7);
    let five = b.hint_felt(a, 0);
    let evals: Vec<Ext> = (1..6).map(|i| Ext(b.hint_felt(a, i).addr())).collect();
    let x = Ext(b.hint_felt(a, 6).addr());
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"entry");
    let mu = t.sample_ext(&mut b);
    b.public(mu.as_cell());
    if !prefix.is_empty() {
        // An aligned synthetic prefix after the entry's 32 bytes (the chunk-boundary case).
        t.absorb_const_bytes(prefix);
    }
    t.absorb_exts_two_case(&mut b, &evals, five, 3, 5, mutation);
    let pre = t.state_digest(&mut b);
    for &c in pre.cells() {
        b.public(c);
    }
    let rho = t.sample_ext(&mut b);
    b.public(rho.as_cell());
    let s = t.state_digest(&mut b);
    for &c in s.cells() {
        b.public(c);
    }
    let d2 = t.sample_ext(&mut b);
    b.public(d2.as_cell());
    t.absorb_ext(&mut b, x);
    let d3 = t.sample_ext(&mut b);
    b.public(d3.as_cell());
    compile(b.finish())
}

/// What the program publishes: `μ`, the round segment's state (its plain `Blake3Std` digest),
/// `ρ`, the state after the draw (over the reversed digest), the draw with no absorb, the draw
/// after `x`.
type Seen = (FEE, [u8; 32], FEE, [u8; 32], FEE, FEE);

fn replay_arena(degree: usize, junk: bool) -> Vec<LfmWord> {
    let mut a = vec![base_word(FE::from(u64::from(degree == 5)))];
    for j in 0..5 {
        let v = if j < degree || junk {
            ext_from(40 + j as u64)
        } else {
            FEE::zero()
        };
        a.push(ext_word(&v));
    }
    a.push(ext_word(&ext_from(77)));
    a
}

fn replay_run(p: &LfmProgram, degree: usize, junk: bool) -> Result<Seen, String> {
    let w = publics(p, replay_arena(degree, junk))?;
    let e = |i: usize| word_as_ext(&w[i]).expect("ext");
    Ok((
        e(0),
        digest_bytes(&w[1..3]),
        e(3),
        digest_bytes(&w[4..6]),
        e(6),
        e(7),
    ))
}

fn replay_native(prefix: &[u8], degree: usize) -> Seen {
    let mut h = Host::new(&[]);
    h.append_bytes(b"entry");
    let mu = h.sample_field_element();
    h.append_bytes(prefix);
    for j in 0..degree {
        h.append_field_element(&ext_from(40 + j as u64));
    }
    // The segment the round hashes: the entry's reversed digest, the prefix, the values.
    let pre = h.state();
    let rho = h.sample_field_element();
    let s = h.state();
    let d2 = h.sample_field_element();
    h.append_field_element(&ext_from(77));
    let d3 = h.sample_field_element();
    (mu, pre, rho, s, d2, d3)
}

/// ★ The continuation after a round at the real 32-byte entry, both degrees: `μ`, `ρ`, the
/// pending state, a draw with no absorb (the buffered candidates and cursor) and a draw after an
/// absorb equal the native transcript's. Mutants, each executing with another `ρ` or later draw:
/// `KeepBufferedCandidatesOnAbsorb` (both degrees), `HashUsesWrongDegree` (both),
/// `WrongLongFinalLen` (degree 5), `WrongFinalFlags` (both), `ShortReadsTailNoDeadZero` with junk
/// past a degree-3 round (the selected draw moves; honest refuses that junk).
#[test]
fn the_replay_continues_after_a_mixed_round_as_native() {
    let honest = replay_program(&[], TwoCaseMutation::Honest);
    for degree in [3, 5] {
        let want = replay_native(&[], degree);
        assert_eq!(
            replay_run(&honest, degree, false).expect("honest"),
            want,
            "degree {degree}"
        );
    }
    assert!(
        replay_run(&honest, 3, true).is_err(),
        "junk past a degree-3 round"
    );
    for (mutation, degrees, junk) in [
        (
            TwoCaseMutation::KeepBufferedCandidatesOnAbsorb,
            &[3usize, 5][..],
            false,
        ),
        (TwoCaseMutation::HashUsesWrongDegree, &[3, 5][..], false),
        (TwoCaseMutation::WrongLongFinalLen, &[5][..], false),
        (TwoCaseMutation::WrongFinalFlags, &[3, 5][..], false),
        (TwoCaseMutation::ShortReadsTailNoDeadZero, &[3][..], true),
    ] {
        let m = replay_program(&[], mutation);
        for &degree in degrees {
            let want = replay_native(&[], degree);
            let got = replay_run(&m, degree, junk).expect("mutant executes");
            assert_eq!(got.0, want.0, "{mutation:?}: μ is before the round");
            assert_ne!(
                got.2, want.2,
                "{mutation:?} at degree {degree}: ρ is native"
            );
        }
    }
}

/// ★ The 1,024-byte chunk boundary: an aligned synthetic prefix puts the round segment at 1,024
/// bytes (degree 3: 32 + 920 + 72) or 1,072 (degree 5: 32 + 920 + 120). The replay's state of the
/// segment (its plain digest), `ρ`, the state over the reversed digest and the later draws equal
/// the in-tree `Blake3Std` transcript's. Each mutant executes with another `ρ`:
/// `RestartAtChunkBoundary` (`CHUNK_START` at block 16), `WrongLongFinalLen` (degree 5),
/// `WrongFinalFlags` (both degrees).
#[test]
fn a_mixed_round_across_the_chunk_boundary_is_blake3_std() {
    let prefix: Vec<u8> = (0..920u32)
        .map(|i| (i.wrapping_mul(29) % 251) as u8 | 1)
        .collect();
    let honest = replay_program(&prefix, TwoCaseMutation::Honest);
    for degree in [3, 5] {
        let want = replay_native(&prefix, degree);
        assert_eq!(
            replay_run(&honest, degree, false).expect("honest"),
            want,
            "degree {degree}"
        );
    }
    for (mutation, degree) in [
        (TwoCaseMutation::RestartAtChunkBoundary, 5usize),
        (TwoCaseMutation::WrongLongFinalLen, 5),
        (TwoCaseMutation::WrongFinalFlags, 3),
        (TwoCaseMutation::WrongFinalFlags, 5),
    ] {
        let m = replay_program(&prefix, mutation);
        let want = replay_native(&prefix, degree);
        let got = replay_run(&m, degree, false).expect("mutant executes");
        assert_ne!(
            got.1, want.1,
            "{mutation:?} at degree {degree}: the segment state is native"
        );
        assert_ne!(
            got.2, want.2,
            "{mutation:?} at degree {degree}: ρ is native"
        );
    }
}

// ---------------- the row probe ----------------

/// Lever B probe: one ladder round (absorb, draw, interpolation) as the B2a bounded tail with two
/// Newton evaluations and a select, against the two-case hash with the shared nest.
#[test]
fn a_round_bounded_or_mixed() {
    let rows = |b: &LfmBuilder, from: usize| {
        let mut r = [0usize; NUM_CHIPS];
        for i in &b.instrs()[from..] {
            let (c, n) = chip_rows_of(i);
            r[c] += n;
        }
        r
    };
    let mut b = builder();
    let a = b.declare_arena(8);
    let evals: [Ext; 5] = core::array::from_fn(|i| Ext(b.hint_felt(a, i as u32).addr()));
    let five: Felt = b.hint_felt(a, 5);
    let claim = Ext(b.hint_felt(a, 6).addr());
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"probe");
    let _ = t.sample_ext(&mut b);
    let state = t.squeezed_state().expect("squeezed");
    let two = b.felt_const(FE::from(2u64));
    let three = b.felt_const(FE::from(3u64));
    // Intern the Newton constants before either arm is measured.
    let _ = emit_sumcheck_round(&mut b, claim, &evals, claim);
    let m = b.instrs().len();
    let count = b.mul_add(five, two, three);
    let mut tb = WhirTranscript::from_squeezed_state(state.clone());
    tb.absorb_exts_bounded(&mut b, &evals, count, &[3, 5]);
    let r = tb.sample_ext(&mut b);
    let hash_b = rows(&b, m);
    let m2 = b.instrs().len();
    let g3 = emit_sumcheck_round(&mut b, claim, &evals[..3], r);
    let g5 = emit_sumcheck_round(&mut b, claim, &evals[..5], r);
    let g = b.select(Bit(five.addr()), g3.as_cell(), g5.as_cell()).0;
    b.public(g);
    let newton_b = rows(&b, m2);
    let m = b.instrs().len();
    let mut tm = WhirTranscript::from_squeezed_state(state);
    tm.absorb_exts_two_case(&mut b, &evals, five, 3, 5, TwoCaseMutation::Honest);
    let r = tm.sample_ext(&mut b);
    let hash_m = rows(&b, m);
    let m2 = b.instrs().len();
    let g = emit_sumcheck_round_3_or_5(&mut b, claim, &evals, r, five, MixedRoundMutation::Honest);
    b.public(g.as_cell());
    let newton_m = rows(&b, m2);
    let sum = |r: &[usize; NUM_CHIPS]| r.iter().sum::<usize>();
    eprintln!(
        "LEVER-B ROUND bounded: hash+draw {} {hash_b:?}, newton {} {newton_b:?}, total {}",
        sum(&hash_b),
        sum(&newton_b) - 1,
        sum(&hash_b) + sum(&newton_b) - 1
    );
    eprintln!(
        "LEVER-B ROUND mixed:   hash+draw {} {hash_m:?}, newton {} {newton_m:?}, total {}",
        sum(&hash_m),
        sum(&newton_m) - 1,
        sum(&hash_m) + sum(&newton_m) - 1
    );
}
