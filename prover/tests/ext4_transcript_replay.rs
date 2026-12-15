//! The recursion VM's WHIR transcript replay against the host sponge, in
//! whichever extension the build selects (the cubic by default, the quartic
//! under the PoC feature `ext4`). The four sequence scripts of
//! `lfm::whir_transcript_kats` run through the emitter (`WhirTranscript` over
//! the lean BLAKE3 tables) and through `DefaultTranscript<_,
//! Blake3StdTranscriptHash>`: every extension challenge, every bounded draw
//! and the final state must agree. A quartic draw is exactly two squeezes of
//! four candidates, the cubic straddles one, so a replay that still counted
//! three coordinates would slip every later candidate.
//!
//! An integration test so it builds under `ext4` without the library's
//! unit-test binary.
//!
//! ```text
//! cargo test -p lambda-vm-prover --test ext4_transcript_replay
//! cargo test -p lambda-vm-prover --features ext4 --test ext4_transcript_replay
//! ```

use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
use lambda_vm_prover::lfm::builder::{Bit, Ext, LfmBuilder};
use lambda_vm_prover::lfm::compiler::{LfmProgram, compile};
use lambda_vm_prover::lfm::edsl::WrapHash;
use lambda_vm_prover::lfm::executor::execute;
use lambda_vm_prover::lfm::validator::validate;
use lambda_vm_prover::lfm::whir_transcript::WhirTranscript;
use lambda_vm_prover::lfm::whir_transcript_kats::{
    Observed, Script, Step, bytes_from, ext_from, run_with, scripts,
};
use lambda_vm_prover::lfm::word::{LfmWord, ext_word, word_as_ext};
use lambda_vm_prover::tables::types::{EXT_DEGREE, FE, FEE};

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
    let mut b = LfmBuilder::new()
        .with_wrap_hash(WrapHash::Blake3)
        .with_b3_lean(true);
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
    for cell in state.iter() {
        b.public(*cell);
    }
    let program = compile(b.finish());
    validate(&program).expect("the replay must be admissible");
    Emitted {
        program,
        ext_count: sampled.len(),
        u64_bits,
    }
}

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

fn observe(script: &Script, emitted: &Emitted) -> Observed {
    let inputs = runtime_inputs(script);
    let arena: Vec<LfmWord> = if inputs.is_empty() {
        vec![[FE::zero(); 4]]
    } else {
        inputs.iter().map(ext_word).collect()
    };
    let exec = execute(&emitted.program, &[arena]).expect("the replay must execute");
    let words: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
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

#[test]
fn the_replay_matches_the_host_sponge_in_the_selected_extension() {
    let mut top_nonzero = 0usize;
    for script in scripts() {
        let emitted = emit_script(script);
        let machine = observe(script, &emitted);
        let host = run_with::<Blake3StdTranscriptHash>(script);
        assert_eq!(machine.ext, host.ext, "{}: challenges", script.name);
        assert_eq!(machine.u64s, host.u64s, "{}: bounded draws", script.name);
        assert_eq!(machine.state, host.state, "{}: state", script.name);
        top_nonzero += host
            .ext
            .iter()
            .filter(|e| e.value()[EXT_DEGREE - 1] != FE::zero())
            .count();
    }
    // The comparison reaches the top coordinate: the host's challenges use it.
    assert!(top_nonzero > 0, "no challenge had a nonzero top coordinate");
    // And an absorbed input uses it too (the scripts' `ext_from` seeds).
    assert_ne!(ext_from(0x2222_2222).value()[EXT_DEGREE - 1], FE::zero());
    println!(
        "transcript replay: EXT_DEGREE {EXT_DEGREE}, {top_nonzero} challenges checked at a nonzero top coordinate"
    );
}

/// Review condition 3 (EXT4-MAP section 10): every consumer binds the top
/// coordinate. Two extension values that differ only in coordinate
/// `EXT_DEGREE - 1` each give the machine the host's challenge after an
/// absorb, the host's WHIR leaf hash, and a public word carrying all four
/// lanes; the two differ in all three. A leaf checked against the first
/// value's root does not execute for the second.
#[test]
fn values_differing_only_in_the_top_coordinate_are_bound_by_every_consumer() {
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::merkle_tree::traits::IsMerkleTreeBackend;
    use lambda_vm_prover::lfm::edsl::WrapDigest;
    use lambda_vm_prover::lfm::whir_open::{BlockValues, emit_block_leaf};
    use lambda_vm_prover::tables::types::GoldilocksExtension;

    let v = ext_from(0x2222_2222);
    let mut top = *v.value();
    top[EXT_DEGREE - 1] = top[EXT_DEGREE - 1] + FE::one();
    let w = FEE::new(top);

    // Hinted value, then a hinted root (two words) the leaf must equal.
    let leaf_program = |check_root: bool| {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(3);
        let x = b.hint_word(arena, 0).as_ext();
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_ext(&mut b, x);
        let c = t.sample_ext(&mut b);
        let leaf = emit_block_leaf(&mut b, BlockValues::Ext(&[x]));
        if check_root {
            let root = WrapDigest::from_pair(b.hint_word(arena, 1), b.hint_word(arena, 2));
            for (l, r) in leaf.iter().zip(root.iter()) {
                let (l, r) = (b.unpack(*l), b.unpack(*r));
                for k in 0..4 {
                    b.assert_eq(l[k], r[k]);
                }
            }
        }
        b.public(x.as_cell());
        b.public(c.as_cell());
        for cell in leaf.iter() {
            b.public(*cell);
        }
        let program = compile(b.finish());
        validate(&program).expect("admissible");
        program
    };
    let host = |value: &FEE| {
        let mut t = DefaultTranscript::<GoldilocksExtension, Blake3StdTranscriptHash>::new(&[]);
        t.append_field_element(value);
        let challenge = t.sample_field_element();
        let leaf = <multilinear::whir_hash::WhirBackend<GoldilocksExtension> as IsMerkleTreeBackend>::hash_data(
            &vec![*value],
        );
        (challenge, leaf)
    };
    let root_words = |leaf: &[u8]| -> Vec<LfmWord> {
        (0..2)
            .map(|w| {
                core::array::from_fn(|h| {
                    let at = 4 * (4 * w + h);
                    FE::from(u64::from(u32::from_le_bytes(
                        leaf[at..at + 4].try_into().expect("four bytes"),
                    )))
                })
            })
            .collect()
    };
    let plain = leaf_program(false);
    let mut seen = Vec::new();
    for value in [&v, &w] {
        let (challenge, leaf) = host(value);
        let mut arena = vec![ext_word(value)];
        arena.extend(root_words(leaf.as_ref()));
        let exec = execute(&plain, &[arena]).expect("executes");
        let words: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        assert_eq!(
            words[0],
            ext_word(value),
            "the public word carries every lane"
        );
        assert_eq!(
            word_as_ext(&words[1]),
            Some(challenge),
            "the host's challenge"
        );
        assert_eq!(
            digest_bytes(&words[2..4]).as_slice(),
            leaf.as_ref(),
            "the host's leaf"
        );
        seen.push((words[0], words[1], digest_bytes(&words[2..4])));
    }
    assert_ne!(seen[0].0, seen[1].0, "public words");
    assert_ne!(seen[0].1, seen[1].1, "challenges");
    assert_ne!(seen[0].2, seen[1].2, "leaf hashes");

    // A leaf checked against v's root: v executes, w does not.
    let checked = leaf_program(true);
    let (_, v_leaf) = host(&v);
    for (value, ok) in [(&v, true), (&w, false)] {
        let mut arena = vec![ext_word(value)];
        arena.extend(root_words(v_leaf.as_ref()));
        assert_eq!(
            execute(&checked, &[arena]).is_ok(),
            ok,
            "a value against the first value's root"
        );
    }
}
