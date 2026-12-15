//! Route 2's level-1 consumers at the build's width (the 160-bit suite's piece 4), each tested at
//! its native boundary against the host: the transcript's post-squeeze state, the descriptor and
//! its public words, the quartic draw and the openings. Every test here runs in both suites (the
//! widths are the build's constants); a test that needs the 160-bit suite says so in its gate.

use crypto::fiat_shamir::is_transcript::IsTranscript;

use crate::lfm::builder::{Cell, LfmBuilder};
use crate::lfm::compiler::compile;
use crate::lfm::executor::execute;
use crate::lfm::transcript_replay::{POST_SQUEEZE_HALVES, POST_SQUEEZE_LEN};
use crate::lfm::whir_transcript::WhirTranscript;
use crate::lfm::word::word_as_ext;
use crate::tables::types::{EXT_DEGREE, FE, FEE};

/// The route-2 programs' builder: the lean hash tables (indexed cap reads).
fn builder() -> LfmBuilder {
    LfmBuilder::new().with_b3_lean(true)
}

/// A value with every coordinate nonzero and distinct (the fourth too, under `ext4`).
fn ext_value(salt: u64) -> FEE {
    FEE::new(core::array::from_fn(|i| {
        FE::from(
            (salt + 1 + i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(7 * i as u32)
                >> 1,
        )
    }))
}

/// The bytes of a program's digest cells, four little-endian bytes a lane.
fn cell_bytes(exec: &crate::lfm::executor::LfmExecution, cells: &[Cell]) -> Vec<u8> {
    cells
        .iter()
        .flat_map(|c| exec.memory.get(c.addr()).expect("written"))
        .flat_map(|x| (x.canonical() as u32).to_le_bytes())
        .collect()
}

/// How the replay carries its sponge between a draw and the next absorb.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carry {
    /// Straight on, no carried state.
    None,
    /// Out through `squeezed_state` and back through `from_squeezed_state` (route 2's carried
    /// sponge: `DualState`, `mux_squeezed_state`).
    State,
    /// Mutant: the carried state with its first half zeroed (under `blake2b-320` a carried tail
    /// byte; otherwise the reversed digest's first half).
    FirstHalfZeroed,
}

/// The replay of: a seed, a value, a draw, a bounded draw (`nbits`), [the carry], a value, a
/// draw, the node-width binding state. Returns the two draws and the state bytes.
fn replay(carry: Carry, nbits: usize) -> (FEE, FEE, Vec<u8>) {
    let mut b = builder();
    let mut t = WhirTranscript::for_builder(&mut b);
    t.absorb_const_bytes(b"route2 160 carry");
    let v1 = b.ext_const(&ext_value(1));
    t.absorb_ext(&mut b, v1);
    let d1 = t.sample_ext(&mut b);
    if nbits > 0 {
        let _ = t.sample_u64_pow2(&mut b, nbits);
    }
    if carry != Carry::None {
        let mut state = t.squeezed_state().expect("a draw leaves a post-squeeze state");
        assert_eq!(state.halves.len(), POST_SQUEEZE_HALVES);
        if carry == Carry::FirstHalfZeroed {
            state.halves[0] = b.felt_const(FE::zero());
        }
        t = WhirTranscript::from_squeezed_state(state);
    }
    let v2 = b.ext_const(&ext_value(2));
    t.absorb_ext(&mut b, v2);
    let d2 = t.sample_ext(&mut b);
    let state = t.state_digest_wide(&mut b);
    b.public(d1.as_cell());
    b.public(d2.as_cell());
    let program = compile(b.finish());
    crate::lfm::validator::validate(&program).expect("admissible");
    let exec = execute(&program, &[]).expect("executes");
    let words: Vec<_> = exec.public_words.iter().map(|(_, w)| *w).collect();
    (
        word_as_ext(&words[0]).expect("first draw"),
        word_as_ext(&words[1]).expect("second draw"),
        cell_bytes(&exec, state.cells()),
    )
}

/// ★ Step 0: the post-squeeze state a route-2 routine carries is the whole segment a squeeze
/// leaves (40 bytes under `blake2b-320`: the carried 8, then the reversed 32), so a draw, a
/// carry out and back, an absorb and a draw equal the host's sponge, before and after a bounded
/// draw moved the output cursor; a carried state missing one byte of it differs.
#[test]
fn a_carried_post_squeeze_state_resumes_the_host_sponge() {
    assert_eq!(
        POST_SQUEEZE_LEN,
        if cfg!(feature = "blake2b-320") { 40 } else { 32 }
    );
    for nbits in [0usize, 13] {
        let mut h = multilinear::whir_hash::whir_sponge();
        h.append_bytes(b"route2 160 carry");
        h.append_field_element(&ext_value(1));
        let c1: FEE = h.sample_field_element();
        if nbits > 0 {
            let _ = h.sample_u64(1 << nbits);
        }
        h.append_field_element(&ext_value(2));
        let c2: FEE = h.sample_field_element();
        let wide = h.binding_state();

        for carry in [Carry::None, Carry::State] {
            let (d1, d2, state) = replay(carry, nbits);
            assert_eq!(d1, c1, "{carry:?}, {nbits} bits: first draw");
            assert_eq!(d2, c2, "{carry:?}, {nbits} bits: draw after the carry");
            assert_eq!(state[..wide.len()], wide[..], "{carry:?}: binding state");
        }
        let (_, d2, _) = replay(Carry::FirstHalfZeroed, nbits);
        assert_ne!(d2, c2, "a carried state missing a byte is another sponge");
    }
    // The fourth coordinate is drawn (the quartic's: a 64-byte draw).
    if EXT_DEGREE == 4 {
        let (d1, d2, _) = replay(Carry::State, 0);
        assert!(
            [d1, d2].iter().any(|d| d.value()[3] != FE::zero()),
            "a draw reaches the fourth coordinate"
        );
    }
}

// ============================ step 1: the descriptor ============================

mod descriptor {
    use super::*;
    use crate::block_whir::slot_plan::{self, SlotSchedule};
    use crate::lfm::block_node::{BlockLayout, ID_WORDS};
    use crate::lfm::edsl::NODE_WORDS;
    use crate::lfm::route2_descriptor::{
        DIGEST_LIMBS, DescDigest, desc_hash, desc_lanes, emit_desc_hash,
    };
    use crate::lfm::route2_front::{
        FRONT_OUTPUT_LEN, V5Mutation, descriptor_v5_prefix, descriptor_v5_with,
        emit_descriptor_v5_cells_with, front_seed,
    };
    use crate::lfm::route2_routing::{RouteCaps, statement_identity};
    use crate::lfm::whir_block::{R2_DESC_PUBLIC_WORDS, STATE_WORDS};
    use crate::lfm::word::{LfmWord, base_word};

    /// The published digest's words as the verifier compares them: every lane of every word.
    fn published_lanes(words: &[LfmWord]) -> Vec<[u32; 4]> {
        words
            .iter()
            .map(|w| {
                core::array::from_fn(|l| u32::try_from(w[l].canonical()).expect("a u32 lane"))
            })
            .collect()
    }

    /// `emit_desc_hash` of `words` (hinted) under `prefix`, its digest published.
    fn circuit_hash(prefix: &[u8; 64], words: &[u64]) -> Vec<[u32; 4]> {
        let mut b = builder();
        let a = b.declare_arena(words.len() as u32);
        let cells: Vec<_> = (0..words.len() as u32)
            .map(|i| b.hint_felt(a, i))
            .collect();
        let digest = emit_desc_hash(&mut b, prefix, &cells);
        assert_eq!(digest.len(), NODE_WORDS, "a node-width digest");
        for &c in digest.cells() {
            b.public(c);
        }
        let program = compile(b.finish());
        crate::lfm::validator::validate(&program).expect("admissible");
        let arena: Vec<LfmWord> = words.iter().map(|&w| base_word(FE::from(w))).collect();
        let exec = execute(&program, &[arena]).expect("executes");
        let words: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        published_lanes(&words)
    }

    /// ★ The descriptor hash on both sides is one hash at the node width: level 1's digest of the
    /// prefix and the words is the host's, lane for lane (a 40-byte digest's two spare lanes
    /// zero), at every length around the 128-byte block (the prefix is the first half of the
    /// first block) and at word values near `p`; the last word's change moves the last lanes.
    #[test]
    fn the_descriptor_hash_is_the_hosts_at_the_node_width() {
        let prefix = descriptor_v5_prefix("KKP", 0).expect("prefix");
        for n in [0usize, 1, 7, 8, 9, 15, 16, 24, 40] {
            let words: Vec<u64> = (0..n as u64)
                .map(|i| match i % 3 {
                    0 => i.wrapping_mul(0x9E37_79B9) & 0xFFFF_FFFF,
                    1 => 0xFFFF_FFFF_0000_0000 - i,
                    _ => i,
                })
                .collect();
            let host = desc_hash(&prefix, &words);
            let want = desc_lanes(&host);
            assert_eq!(circuit_hash(&prefix, &words), want.to_vec(), "{n} words");
            if cfg!(feature = "blake2b-320") {
                assert_eq!(want[NODE_WORDS - 1][2..], [0, 0], "the spare lanes");
                assert_ne!(host[32..], [0u8; 8], "the digest's last 8 bytes are output");
            }
            if let Some(last) = words.len().checked_sub(1) {
                let mut moved = words.clone();
                moved[last] ^= 1;
                assert_ne!(desc_hash(&prefix, &moved), host, "{n}: the last word binds");
            }
        }
    }

    /// The fixture tuple of `route2_front`'s v5 tests: a last K group and the page group.
    const CLASSES: &str = "KKP";

    fn no_routes(_: char) -> Option<RouteCaps> {
        None
    }

    fn absent_schedule(classes: &str) -> SlotSchedule {
        let slots = crate::lfm::route2_descriptor::slots_of(classes).expect("slots");
        let mut records = Vec::new();
        for (class, kind) in slots {
            records.extend([kind, 0, 0, class as u8]);
            records.extend([0u8; 8]);
        }
        SlotSchedule {
            classes: classes.to_string(),
            records,
            digest: core::array::from_fn(|_| 0),
            member_slots: Vec::new(),
        }
    }

    fn openings_of(classes: &str) -> Vec<(usize, usize)> {
        let last_k = slot_plan::last_k(classes);
        classes
            .chars()
            .enumerate()
            .map(|(g, c)| {
                let (hs, ts) = crate::lfm::route2_open::opening_envelope(c, Some(g) == last_k)
                    .expect("an envelope");
                (*hs.start(), *ts.start())
            })
            .collect()
    }

    fn members_of(classes: &str) -> Vec<u64> {
        let slots = crate::lfm::route2_descriptor::slots_of(classes)
            .expect("slots")
            .len();
        vec![0; slots * crate::lfm::route2_open::MEMBER_RECORD_WORDS]
    }

    /// A statement's v5 descriptor: (digest, arena) from its bytes `s`, the flat id `legacy`.
    fn v5(s: &[u8], legacy: &DescDigest) -> (DescDigest, Vec<u64>) {
        let identity = statement_identity(&[s.to_vec()]);
        let seed = front_seed(s).expect("admissible");
        let output: Vec<u8> = (0..FRONT_OUTPUT_LEN).map(|i| (i as u8) ^ 0x5A).collect();
        let (_, digest, arena) = descriptor_v5_with(
            &identity,
            0,
            &absent_schedule(CLASSES),
            &[],
            no_routes,
            &openings_of(CLASSES),
            &members_of(CLASSES),
            &seed,
            &output,
            legacy,
        )
        .expect("v5");
        (digest, arena)
    }

    /// Level 1's v5 digest over `arena` (the tuple's one program), published.
    fn v5_circuit(arena: &[u64]) -> Vec<[u32; 4]> {
        let mut b = builder();
        let a = b.declare_arena(arena.len() as u32);
        let cells =
            emit_descriptor_v5_cells_with(&mut b, a, 0, CLASSES, 0, no_routes, V5Mutation::Honest)
                .expect("v5 cells");
        assert_eq!(cells.end as usize, arena.len(), "the arena's end");
        assert_eq!(cells.identity.len(), DIGEST_LIMBS);
        assert_eq!(cells.legacy_id.len(), DIGEST_LIMBS);
        for &c in cells.v4.v3.v2.digest.cells() {
            b.public(c);
        }
        let program = compile(b.finish());
        crate::lfm::validator::validate(&program).expect("admissible");
        let words: Vec<LfmWord> = arena.iter().map(|&w| base_word(FE::from(w))).collect();
        let exec = execute(&program, &[words]).expect("executes");
        let words: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        published_lanes(&words)
    }

    /// ★ Descriptor v5 on both sides: two statements of one tuple run ONE program and each
    /// publishes its own host digest (node-width lanes, the identity and flat id as
    /// [`DIGEST_LIMBS`] limbs). A flat id differing only in its last byte (past 32 bytes under
    /// `blake2b-320`) moves the host digest, and the program publishes the moved one: the
    /// verifier's comparison refuses the other statement's words.
    #[test]
    fn descriptor_v5_binds_every_identity_byte_on_both_sides() {
        let s1: Vec<u8> = (0..392u32).map(|i| (i as u8).wrapping_mul(29) | 1).collect();
        let s2: Vec<u8> = (0..464u32).map(|i| (i as u8).wrapping_mul(31) | 1).collect();
        let (d1, a1) = v5(&s1, &crate::statement::elf_digest(&s1));
        let (d2, a2) = v5(&s2, &crate::statement::elf_digest(&s2));
        assert_eq!(a1.len(), a2.len(), "one tuple, one arena shape");
        assert_ne!(d1, d2);
        assert_eq!(v5_circuit(&a1), desc_lanes(&d1).to_vec(), "statement 1");
        assert_eq!(v5_circuit(&a2), desc_lanes(&d2).to_vec(), "statement 2");
        // The flat id's last byte.
        let mut moved = crate::statement::elf_digest(&s1);
        let last = moved.len() - 1;
        moved[last] ^= 0x80;
        let (dm, am) = v5(&s1, &moved);
        assert_ne!(dm, d1, "the flat id's last byte moves the descriptor");
        let published = v5_circuit(&am);
        assert_eq!(published, desc_lanes(&dm).to_vec());
        assert_ne!(published, desc_lanes(&d1).to_vec(), "and the comparison refuses it");
    }

    /// The fixed block's public words: `ID_WORDS + STATE_WORDS + 48 + R2_DESC_PUBLIC_WORDS`, 54
    /// at 32-byte nodes and 57 under `blake2b-320`; the descriptor words sit after the output
    /// halves and the comparison reads every lane of them.
    #[test]
    fn a_closed_fixed_block_publishes_one_node_of_descriptor() {
        let layout = BlockLayout::top(STATE_WORDS, 48).with_desc(R2_DESC_PUBLIC_WORDS);
        let want = if cfg!(feature = "blake2b-320") { 57 } else { 54 };
        assert_eq!(layout.total(), want);
        assert_eq!(R2_DESC_PUBLIC_WORDS, NODE_WORDS);
        assert_eq!(ID_WORDS, NODE_WORDS);
        assert_eq!(layout.desc(0), ID_WORDS + STATE_WORDS + 48);
        // The verifier's lanes of a digest: spare lanes zero, every byte in a lane.
        let d: DescDigest = core::array::from_fn(|i| (i as u8).wrapping_mul(37) | 1);
        let lanes = desc_lanes(&d);
        let bytes: Vec<u8> = lanes.iter().flatten().flat_map(|l| l.to_le_bytes()).collect();
        assert_eq!(bytes[..d.len()], d[..]);
        assert!(bytes[d.len()..].iter().all(|&x| x == 0));
    }
}

// ============================ step 3: the quartic draw ============================

mod draws {
    use super::*;
    use crate::lfm::route2_routing::{DRAW_KEEPS_CURSOR, emit_counted_draws};
    use crate::lfm::word::{LfmWord, base_word};

    /// Combine-draw slots of the test's bin.
    const D_CAP: usize = 3;

    /// ONE program for every live count: a bin entered post-squeeze, `D_CAP` counted draws, then
    /// a draw before the next append (phase C's first ξ), an append and a draw. Published: the
    /// `D_CAP` draws, ξ, the last draw.
    fn program() -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let a = b.declare_arena(D_CAP as u32);
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"route2 160 bin");
        let v0 = b.ext_const(&ext_value(7));
        t.absorb_ext(&mut b, v0);
        let _ = t.sample_ext(&mut b);
        let more: Vec<_> = (0..D_CAP as u32).map(|i| b.hint_felt(a, i)).collect();
        let (draws, dual) = emit_counted_draws(&mut b, &t, &more);
        let mut d = dual.clone();
        let xi = d.sample_ext(&mut b);
        let mut after = d.collapse(&mut b);
        let v1 = b.ext_const(&ext_value(8));
        after.absorb_ext(&mut b, v1);
        let last = after.sample_ext(&mut b);
        for e in draws.iter().chain([&xi, &last]) {
            b.public(e.as_cell());
        }
        compile(b.finish())
    }

    /// The host: the same bin with `d` live draws.
    fn host(d: usize) -> Vec<FEE> {
        let mut h = multilinear::whir_hash::whir_sponge();
        h.append_bytes(b"route2 160 bin");
        h.append_field_element(&ext_value(7));
        let _: FEE = h.sample_field_element();
        let mut out: Vec<FEE> = (0..d).map(|_| h.sample_field_element()).collect();
        out.push(h.sample_field_element());
        h.append_field_element(&ext_value(8));
        out.push(h.sample_field_element());
        out
    }

    /// ★ Step 3: a bin's counted draws at their native site. The live draws are the host's, and
    /// the state after the live count `D` (any of `0..=D_CAP`, one program) continues as the
    /// host's: a draw before the append (ξ) and a draw after it. On the quartic a draw keeps the
    /// cursor, so the state is selected outright and carried once; every draw reaches the fourth
    /// coordinate's candidates.
    #[test]
    fn counted_draws_continue_the_host_sponge_at_every_live_count() {
        assert_eq!(DRAW_KEEPS_CURSOR, EXT_DEGREE == 4);
        let program = program();
        crate::lfm::validator::validate(&program).expect("admissible");
        let mut fourth = false;
        for d in 0..=D_CAP {
            let arena: Vec<LfmWord> = (0..D_CAP)
                .map(|i| base_word(FE::from(u64::from(i < d))))
                .collect();
            let exec = execute(&program, &[arena]).expect("executes");
            let got: Vec<FEE> = exec
                .public_words
                .iter()
                .map(|(_, w)| word_as_ext(w).expect("an ext"))
                .collect();
            let want = host(d);
            assert_eq!(got[..d], want[..d], "D = {d}: the live draws");
            assert_eq!(got[D_CAP], want[d], "D = {d}: the draw before the append");
            assert_eq!(got[D_CAP + 1], want[d + 1], "D = {d}: the draw after it");
            fourth |= EXT_DEGREE == 4 && got.iter().any(|e| e.value()[EXT_DEGREE - 1] != FE::zero());
        }
        assert!(EXT_DEGREE != 4 || fourth, "the fourth coordinate is drawn");
    }
}
