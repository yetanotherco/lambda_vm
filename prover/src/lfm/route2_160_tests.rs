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
        let mut state = t
            .squeezed_state()
            .expect("a draw leaves a post-squeeze state");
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
        if cfg!(feature = "blake2b-320") {
            40
        } else {
            32
        }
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
            [d1, d2]
                .iter()
                .any(|d| d.value()[EXT_DEGREE - 1] != FE::zero()),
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
            .map(|w| core::array::from_fn(|l| u32::try_from(w[l].canonical()).expect("a u32 lane")))
            .collect()
    }

    /// `emit_desc_hash` of `words` (hinted) under `prefix`, its digest published.
    fn circuit_hash(prefix: &[u8; 64], words: &[u64]) -> Vec<[u32; 4]> {
        let mut b = builder();
        let a = b.declare_arena(words.len() as u32);
        let cells: Vec<_> = (0..words.len() as u32).map(|i| b.hint_felt(a, i)).collect();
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
        // At least one word: every descriptor has records (the 32-byte build's resumed chain
        // starts past the prefix block, so it has no empty message).
        for n in [1usize, 7, 8, 9, 15, 16, 24, 40] {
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
            &crate::block_whir::slot_plan::split_labels(
                &CLASSES.chars().map(Some).collect::<Vec<_>>(),
                None,
            )
            .expect("labels"),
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
        let s1: Vec<u8> = (0..392u32)
            .map(|i| (i as u8).wrapping_mul(29) | 1)
            .collect();
        let s2: Vec<u8> = (0..464u32)
            .map(|i| (i as u8).wrapping_mul(31) | 1)
            .collect();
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
        assert_ne!(
            published,
            desc_lanes(&d1).to_vec(),
            "and the comparison refuses it"
        );
    }

    /// Lane 134: a ceiling descriptor of `classes` with `presence`, every slot absent but the
    /// first slot of each group named in `live` (height 5).
    fn ceiling_v5(classes: &str, presence: &[bool], live: &[usize]) -> (DescDigest, Vec<u64>) {
        let s: Vec<u8> = (0..392u32)
            .map(|i| (i as u8).wrapping_mul(29) | 1)
            .collect();
        let identity = statement_identity(std::slice::from_ref(&s));
        let seed = front_seed(&s).expect("admissible");
        let output: Vec<u8> = (0..FRONT_OUTPUT_LEN).map(|i| (i as u8) ^ 0x5A).collect();
        let mut schedule = absent_schedule(classes);
        let mut first = 0usize;
        for (g, c) in classes.chars().enumerate() {
            if live.contains(&g) {
                let r = &mut schedule.records[first * 12..first * 12 + 12];
                r[1] = 1;
                r[2] = 5;
            }
            first += slot_plan::class_list(c)
                .iter()
                .map(|(_, n)| n)
                .sum::<usize>();
        }
        let labels = crate::block_whir::slot_plan::split_labels(
            &classes.chars().map(Some).collect::<Vec<_>>(),
            None,
        )
        .expect("labels");
        let (_, digest, arena) = crate::lfm::route2_front::descriptor_v5_with_presence(
            &identity,
            0,
            &schedule,
            &[],
            no_routes,
            &openings_of(classes),
            &members_of(classes),
            &seed,
            &output,
            &crate::statement::elf_digest(&s),
            &labels,
            Some(presence),
        )
        .expect("ceiling v5");
        (digest, arena)
    }

    /// Level 1's ceiling descriptor over `arena`: its published digest, or the execution's refusal.
    fn ceiling_circuit(classes: &str, arena: &[u64]) -> Result<Vec<[u32; 4]>, String> {
        let mut b = builder();
        let a = b.declare_arena(arena.len() as u32);
        let cells = crate::lfm::route2_front::emit_descriptor_v5_cells_ceiling(
            &mut b,
            a,
            0,
            classes,
            0,
            no_routes,
            V5Mutation::Honest,
            true,
        )
        .expect("ceiling cells");
        assert_eq!(cells.end as usize, arena.len(), "the arena's end");
        for &c in cells.v4.v3.v2.digest.cells() {
            b.public(c);
        }
        let program = compile(b.finish());
        crate::lfm::validator::validate(&program).expect("admissible");
        let words: Vec<LfmWord> = arena.iter().map(|&w| base_word(FE::from(w))).collect();
        let exec = execute(&program, &[words]).map_err(|e| format!("{e:?}"))?;
        let words: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        Ok(published_lanes(&words))
    }

    /// ★ Lane 134, site 1: the ceiling descriptor's PRESENCE record on both sides. `KKKP`: the
    /// two non-last K are maskable. An honest presence (group 1 absent) publishes the host's
    /// digest, and the digest differs from the all-present one (the verifier's comparison refuses
    /// a presence the host did not derive). Level 1 refuses a present slot in an absent group (a
    /// real group claimed absent), an absent page group or last K, and a non-boolean cell.
    /// Mutations (scratch, reverted; review R-160-FKINTEG M3(a)): `p_slot · (1 - p_group) = 0`
    /// removed executes the real group claimed absent; the page-group pin or the last-K pin
    /// removed executes that position absent with its slots absent.
    #[test]
    fn a_ceiling_descriptor_binds_presence_on_both_sides() {
        const T: &str = "KKKP";
        let honest = [true, false, true, true];
        let (d, a) = ceiling_v5(T, &honest, &[0, 2, 3]);
        assert_eq!(
            ceiling_circuit(T, &a),
            Ok(desc_lanes(&d).to_vec()),
            "honest"
        );
        // An absent group claimed present (its slots empty): the program runs, the digest moves.
        let (d1, a1) = ceiling_v5(T, &[true; 4], &[0, 2, 3]);
        assert_ne!(d1, d, "presence is hashed");
        assert_eq!(ceiling_circuit(T, &a1), Ok(desc_lanes(&d1).to_vec()));
        // A real group claimed absent (its slot present): refused in level 1.
        let (_, a2) = ceiling_v5(T, &honest, &[0, 1, 2, 3]);
        assert!(
            ceiling_circuit(T, &a2).is_err(),
            "a present slot in an absent group"
        );
        // The last K or the page group absent: refused, with its slots present (the slot gate)
        // and with them absent too (review R-160-FKINTEG M3(a): only the pin refuses; mutation,
        // scratch, reverted: the page-group pin or the last-K pin removed from
        // `emit_presence_checks` executes that forged presence).
        for g in [2usize, 3] {
            let mut p = [true; 4];
            p[g] = false;
            let (_, a3) = ceiling_v5(T, &p, &[0, 2, 3]);
            assert!(ceiling_circuit(T, &a3).is_err(), "group {g} absent");
            let live: Vec<usize> = [0usize, 2, 3].into_iter().filter(|&x| x != g).collect();
            let (_, a5) = ceiling_v5(T, &p, &live);
            assert!(
                ceiling_circuit(T, &a5).is_err(),
                "group {g} absent, its slots absent"
            );
        }
        // A presence cell of 2: refused.
        let mut a4 = a.clone();
        let at = a4.len() - crate::lfm::route2_front::FRONT_RECORD_WORDS - T.len() + 1;
        assert_eq!(a4[at], 0, "group 1's presence word");
        a4[at] = 2;
        assert!(ceiling_circuit(T, &a4).is_err(), "a non-boolean presence");
    }

    /// Level 1's ceiling descriptor followed by a K leaf's `publish_ceiling_run` over the
    /// descriptor's own presence cells (the composition `emit_leaf_over` makes): the published
    /// digest and the run word, or the execution's refusal.
    fn ceiling_run_circuit(
        classes: &str,
        arena: &[u64],
        groups: &[usize],
    ) -> Result<(Vec<[u32; 4]>, LfmWord), String> {
        let mut b = builder();
        let a = b.declare_arena(arena.len() as u32);
        let cells = crate::lfm::route2_front::emit_descriptor_v5_cells_ceiling(
            &mut b,
            a,
            0,
            classes,
            0,
            no_routes,
            V5Mutation::Honest,
            true,
        )
        .expect("ceiling cells");
        for &c in cells.v4.v3.v2.digest.cells() {
            b.public(c);
        }
        let presence = cells.presence.as_deref().expect("ceiling presence");
        crate::lfm::block_node::publish_ceiling_run(&mut b, groups, 'K', presence);
        let program = compile(b.finish());
        let words: Vec<LfmWord> = arena.iter().map(|&w| base_word(FE::from(w))).collect();
        let exec = execute(&program, &[words]).map_err(|e| format!("{e:?}"))?;
        let mut words: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        let run = words.pop().expect("the run word");
        Ok((published_lanes(&words), run))
    }

    /// Review R-SHAPEFREE (Opus) test 4, the presence flip ported to a ceiling run: the run is
    /// computed from the digest-bound presence cells. A cell flipped against the host's digest
    /// moves the published digest (the verifier's comparison refuses it); a non-maskable cell
    /// (the true-last K) set to 0, or a non-boolean cell, is refused in the leaf itself.
    #[test]
    fn a_ceiling_run_follows_the_digest_bound_presence() {
        const T: &str = "KKKP";
        let honest = [true, false, true, true];
        let (d, a) = ceiling_v5(T, &honest, &[0, 2, 3]);
        let k =
            |begin: u64, end: u64, total: u64| [u64::from(b'K'), begin, end, total].map(FE::from);
        assert_eq!(
            ceiling_run_circuit(T, &a, &[0, 1, 2]),
            Ok((desc_lanes(&d).to_vec(), k(0, 2, 3))),
            "honest"
        );
        let at = a.len() - crate::lfm::route2_front::FRONT_RECORD_WORDS - T.len() + 1;
        assert_eq!(
            (a[at], a[at + 1]),
            (0, 1),
            "groups 1 and 2's presence words"
        );
        // Group 1 flipped present against the digest: the run grows, and the digest moves.
        let mut flipped = a.clone();
        flipped[at] = 1;
        let (digest, run) = ceiling_run_circuit(T, &flipped, &[0, 1, 2]).expect("executes");
        assert_eq!(run, k(0, 3, 4));
        assert_ne!(
            digest,
            desc_lanes(&d).to_vec(),
            "the verifier's comparison refuses it"
        );
        // The true-last K flipped absent: refused by its pin.
        let mut last = a.clone();
        last[at + 1] = 0;
        assert!(
            ceiling_run_circuit(T, &last, &[0, 1, 2]).is_err(),
            "last K absent"
        );
        // A non-boolean cell: refused.
        let mut two = a.clone();
        two[at] = 2;
        assert!(
            ceiling_run_circuit(T, &two, &[0, 1, 2]).is_err(),
            "presence 2"
        );
    }

    /// The fixed block's public words: `ID_WORDS + STATE_WORDS + 48 + R2_DESC_PUBLIC_WORDS`, 54
    /// at 32-byte nodes and 57 under `blake2b-320`; the descriptor words sit after the output
    /// halves and the comparison reads every lane of them.
    #[test]
    fn a_closed_fixed_block_publishes_one_node_of_descriptor() {
        let layout = BlockLayout::top(STATE_WORDS, 48).with_desc(R2_DESC_PUBLIC_WORDS);
        let want = if cfg!(feature = "blake2b-320") {
            57
        } else {
            54
        };
        assert_eq!(layout.total(), want);
        assert_eq!(R2_DESC_PUBLIC_WORDS, NODE_WORDS);
        assert_eq!(ID_WORDS, NODE_WORDS);
        assert_eq!(layout.desc(0), ID_WORDS + STATE_WORDS + 48);
        // The verifier's lanes of a digest: spare lanes zero, every byte in a lane.
        let d: DescDigest = core::array::from_fn(|i| (i as u8).wrapping_mul(37) | 1);
        let lanes = desc_lanes(&d);
        let bytes: Vec<u8> = lanes
            .iter()
            .flatten()
            .flat_map(|l| l.to_le_bytes())
            .collect();
        assert_eq!(bytes[..d.len()], d[..]);
        assert!(bytes[d.len()..].iter().all(|&x| x == 0));
    }
}

// ============================ lane 134: the ceiling front ============================

mod ceiling_front {
    use super::*;
    use crate::lfm::word::{LfmWord, base_word};

    const NODE: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;

    fn root(salt: u8) -> Vec<u8> {
        (0..NODE as u8).map(|i| i.wrapping_mul(37) ^ salt).collect()
    }

    /// ONE program over three hinted roots: the first and last absorbed always, the middle one
    /// under a hinted presence cell, then a draw (published).
    fn program() -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let dw = crate::lfm::edsl::NODE_WORDS;
        let a = b.declare_arena((3 * dw + 1) as u32);
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"lane 134 front!!");
        let roots: Vec<Vec<Cell>> = (0..3)
            .map(|r| {
                (0..dw)
                    .map(|w| b.hint_word(a, (r * dw + w) as u32))
                    .collect()
            })
            .collect();
        let p = b.hint_felt(a, (3 * dw) as u32);
        t.absorb_root(&mut b, crate::lfm::edsl::WrapDigest::from_cells(&roots[0]));
        t.absorb_root_if(
            &mut b,
            p,
            crate::lfm::edsl::WrapDigest::from_cells(&roots[1]),
        );
        t.absorb_root(&mut b, crate::lfm::edsl::WrapDigest::from_cells(&roots[2]));
        let z = t.sample_ext(&mut b);
        b.public(z.as_cell());
        compile(b.finish())
    }

    fn host(roots: &[Vec<u8>]) -> FEE {
        let mut h = multilinear::whir_hash::whir_sponge();
        h.append_bytes(b"lane 134 front!!");
        for r in roots {
            h.append_bytes(r);
        }
        h.sample_field_element()
    }

    /// ★ Lane 134, site 2: a maskable group's root absorbed under its presence cell. Absent, the
    /// draw is the host's over the present roots alone (the native transcript of the smaller
    /// statement); present, the host's over all three. One program for both.
    #[test]
    fn an_absent_roots_absorb_is_the_native_transcript() {
        let program = program();
        let rs = [root(1), root(2), root(3)];
        for present in [false, true] {
            let mut arena: Vec<LfmWord> = Vec::new();
            for r in &rs {
                arena.extend(crate::lfm::proof_arena::commitment_words_for(
                    r,
                    crate::lfm::edsl::WrapHash::default(),
                ));
            }
            arena.push(base_word(FE::from(u64::from(present))));
            let exec = execute(&program, &[arena]).expect("executes");
            let z = word_as_ext(&exec.public_words[0].1).expect("an ext");
            let want = if present {
                host(&rs)
            } else {
                host(&[rs[0].clone(), rs[2].clone()])
            };
            assert_eq!(z, want, "present {present}");
        }
    }
}

/// Review R-160-FKINTEG M3(b): the ceiling front's production helpers on unit programs.
mod ceiling_front_sites {
    use super::*;
    use crate::lfm::word::{LfmWord, base_word};

    const NODE: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;

    fn root(salt: u8) -> Vec<u8> {
        (0..NODE as u8).map(|i| i.wrapping_mul(41) ^ salt).collect()
    }

    /// Groups of the roots program: (first root, root count); the first two maskable.
    const GROUPS: [(usize, usize); 3] = [(0, 2), (2, 1), (3, 1)];
    const MASKABLE: [bool; 3] = [true, true, false];

    /// ONE program: four hinted roots in three groups, two presence cells, the production
    /// [`absorb_ceiling_roots`], then a draw (published).
    fn roots_program() -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let dw = crate::lfm::edsl::NODE_WORDS;
        let a = b.declare_arena((4 * dw + 2) as u32);
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"fk-tests2 roots!");
        let carried: Vec<Cell> = (0..4 * dw).map(|w| b.hint_word(a, w as u32)).collect();
        let p: Vec<crate::lfm::builder::Felt> = (0..2)
            .map(|i| b.hint_felt(a, (4 * dw + i) as u32))
            .collect();
        let presence = [p[0], p[1], b.felt_const(FE::one())];
        crate::lfm::whir_block::absorb_ceiling_roots(
            &mut b, &mut t, &MASKABLE, &presence, &GROUPS, &carried,
        );
        let z = t.sample_ext(&mut b);
        b.public(z.as_cell());
        compile(b.finish())
    }

    fn roots_draw(program: &crate::lfm::compiler::LfmProgram, rs: &[Vec<u8>], p: [u64; 2]) -> FEE {
        let mut arena: Vec<LfmWord> = Vec::new();
        for r in rs {
            arena.extend(crate::lfm::proof_arena::commitment_words_for(
                r,
                crate::lfm::edsl::WrapHash::default(),
            ));
        }
        arena.extend(p.map(|x| base_word(FE::from(x))));
        let exec = execute(program, &[arena]).expect("executes");
        word_as_ext(&exec.public_words[0].1).expect("an ext")
    }

    fn host(rs: &[&Vec<u8>]) -> FEE {
        let mut h = multilinear::whir_hash::whir_sponge();
        h.append_bytes(b"fk-tests2 roots!");
        for r in rs {
            h.append_bytes(r);
        }
        h.sample_field_element()
    }

    /// ★ M3(b), `whir_block.rs` ceiling front: every PRESENT group's roots are absorbed, in
    /// order, and an absent group's are not. For each presence of the two maskable groups the
    /// draw is the host's over exactly the present groups' roots, and a present root changed in
    /// one byte moves the draw. Mutations (scratch, reverted): `absorb_root_if` under
    /// `presence[g + 1]` (a wrong presence index), and a maskable group's roots skipped; each
    /// makes some present group's root unabsorbed and the host compare fails.
    #[test]
    fn a_ceiling_front_absorbs_every_present_groups_roots() {
        let program = roots_program();
        let rs = [root(1), root(2), root(3), root(4)];
        for p in [[1u64, 1], [1, 0], [0, 1], [0, 0]] {
            let mut want: Vec<&Vec<u8>> = Vec::new();
            for (g, &(at, n)) in GROUPS.iter().enumerate() {
                if g >= 2 || p[g] == 1 {
                    want.extend(&rs[at..at + n]);
                }
            }
            assert_eq!(roots_draw(&program, &rs, p), host(&want), "presence {p:?}");
            // A present group's root changed: the draw moves.
            for (g, &(at, _)) in GROUPS.iter().enumerate() {
                if g < 2 && p[g] == 0 {
                    continue;
                }
                let mut bad = rs.clone();
                bad[at][NODE - 1] ^= 1;
                assert_ne!(
                    roots_draw(&program, &bad, p),
                    roots_draw(&program, &rs, p),
                    "presence {p:?}: group {g}'s root is absorbed"
                );
            }
        }
    }

    /// ★ M3(b), the ceiling fork's native index: position `g`'s rank among the present
    /// positions. Mutation (scratch, reverted): the sum over `presence[..=g]` moves every rank
    /// after a present position.
    #[test]
    fn a_ceiling_fork_index_is_the_rank_among_present_positions() {
        let presence = [1u64, 0, 1, 1, 0, 1];
        let mut b = builder();
        let a = b.declare_arena(presence.len() as u32);
        let cells: Vec<crate::lfm::builder::Felt> = (0..presence.len())
            .map(|i| b.hint_felt(a, i as u32))
            .collect();
        let zero = b.felt_const(FE::zero());
        for g in 0..presence.len() {
            let n = crate::lfm::whir_block::ceiling_fork_rank(&mut b, &cells, g, zero);
            b.public(n.as_cell());
        }
        let program = compile(b.finish());
        let arena: Vec<LfmWord> = presence.iter().map(|&x| base_word(FE::from(x))).collect();
        let exec = execute(&program, &[arena]).expect("executes");
        let got: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        let want: Vec<LfmWord> = [0u64, 1, 1, 2, 3, 3]
            .iter()
            .map(|&x| base_word(FE::from(x)))
            .collect();
        assert_eq!(got, want);
    }

    /// ★ M3(b), `r2_ceiling_live`: a maskable group's answer slot is live only when its group is
    /// present (`p_g`, or `p_g · l`), the true-last K and the page group keep their bits.
    /// `KKKP`, slots 1-2-1-1. Mutations (scratch, reverted): the presence product dropped
    /// (`(true, Some(l)) => Some(l)`), and a slot gated by `presence[g + 1]`; each leaves a slot
    /// live in an absent group (or dead in a present one) and the compare fails.
    #[test]
    fn a_ceiling_live_bit_is_gated_by_its_own_groups_presence() {
        const T: &str = "KKKP";
        let slots = [1usize, 2, 1, 1];
        let run = |p: [u64; 2], l: u64| -> Vec<LfmWord> {
            let mut b = builder();
            let a = b.declare_arena(4);
            let p0 = b.hint_felt(a, 0);
            let p1 = b.hint_felt(a, 1);
            let l1 = b.hint_felt(a, 2);
            let l3 = b.hint_felt(a, 3);
            let one = b.felt_const(FE::one());
            let presence = [p0, p1, one, one];
            let live = vec![None, None, Some(l1), None, Some(l3)];
            let out =
                crate::lfm::whir_block::r2_ceiling_live_slots(&mut b, &slots, T, &presence, live)
                    .expect("live bits");
            for bit in out {
                let c = bit.unwrap_or(one);
                b.public(c.as_cell());
            }
            let program = compile(b.finish());
            let arena: Vec<LfmWord> = [p[0], p[1], l, l]
                .iter()
                .map(|&x| base_word(FE::from(x)))
                .collect();
            let exec = execute(&program, &[arena]).expect("executes");
            exec.public_words.iter().map(|(_, w)| *w).collect()
        };
        for p in [[1u64, 1], [1, 0], [0, 1], [0, 0]] {
            for l in [0u64, 1] {
                // Group 0: p0; group 1: p1, p1 · l; group 2 (last K): untouched (1 when None);
                // group 3 (page): l.
                let want: Vec<LfmWord> = [p[0], p[1], p[1] * l, 1, l]
                    .iter()
                    .map(|&x| base_word(FE::from(x)))
                    .collect();
                assert_eq!(run(p, l), want, "presence {p:?}, l {l}");
            }
        }
    }
}

// ============================ lane 134: the gated position ============================

mod ceiling_gate {
    use super::*;
    use crate::lfm::word::{LfmWord, base_word, ext_word};

    /// ONE program: a hinted presence `p` gates a block holding `a = 5` (base), `x · inv = 1`
    /// (`inv = 1 / x`, extension) and an extension assert `y = 7`; then ungated, `p` held boolean.
    fn program() -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let ar = b.declare_arena(4);
        let p = b.hint_felt(ar, 0);
        let a = b.hint_felt(ar, 1);
        let x = b.hint_word(ar, 2).as_ext();
        let y = b.hint_word(ar, 3).as_ext();
        let sq = b.mul(p, p);
        b.assert_eq(sq, p);
        b.set_gate(Some(p));
        let five = b.felt_const(FE::from(5u64));
        b.assert_eq(a, five);
        let one = b.ext_const(&FEE::one());
        let inv = b.ediv(one, x);
        let back = b.emul(x, inv);
        b.assert_eq_ext(back, one);
        let seven = b.ext_const(&FEE::from(7u64));
        b.assert_eq_ext(y, seven);
        b.set_gate(None);
        let program = compile(b.finish());
        crate::lfm::validator::validate(&program).expect("a gated program is admissible");
        program
    }

    fn run(p: u64, a: u64, x: u64, y: u64) -> bool {
        let arena: Vec<LfmWord> = vec![
            base_word(FE::from(p)),
            base_word(FE::from(a)),
            ext_word(&FEE::from(x)),
            ext_word(&FEE::from(y)),
        ];
        execute(&program(), &[arena]).is_ok()
    }

    /// ★ Lane 134, site 3: the builder gate. Present (`p = 1`) every check is today's: an honest
    /// witness executes, and a wrong base value, a zero divisor or a wrong extension value is
    /// refused. Absent (`p = 0`) a zero witness and a wrong one both execute. A non-boolean `p` is
    /// refused by the ungated boolean check.
    #[test]
    fn the_gate_is_todays_check_when_present_and_vacuous_when_absent() {
        assert!(run(1, 5, 3, 7), "present, honest");
        assert!(!run(1, 6, 3, 7), "present, a wrong base value");
        assert!(!run(1, 5, 0, 7), "present, a zero divisor");
        assert!(!run(1, 5, 3, 8), "present, a wrong extension value");
        assert!(run(0, 0, 0, 0), "absent, a zero witness");
        assert!(run(0, 6, 0, 8), "absent, any witness");
        assert!(!run(2, 5, 3, 7), "a presence of 2");
    }

    /// Arena of [`kinds_program`]: `p`, a select bit, a packed lane, a cap index, a divisor, a
    /// bounded segment's length, two cap nodes.
    const KINDS_ARENA: u32 = 8;

    /// ONE program with every gated kind but the plain division (above) under one gate: a select
    /// on a hinted bit whose output is asserted, a hinted lane packed into a BLAKE2b block (whose
    /// lanes must be `u32`), a cap read at a hinted index (whose node must exist), a constant
    /// numerator over a hinted divisor (the read quotient: `3 / x`, its product with `x` asserted),
    /// and a bounded BLAKE2b segment at a hinted length (`B2Count::Word`, the counter the gate
    /// does not touch: its one-hot over {0, 4} asserted under the gate).
    fn kinds_program() -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let ar = b.declare_arena(KINDS_ARENA);
        let p = b.hint_felt(ar, 0);
        let bit = b.hint_felt(ar, 1);
        let lane = b.hint_felt(ar, 2);
        let index = b.hint_felt(ar, 3);
        let x = b.hint_felt(ar, 4);
        let len = b.hint_felt(ar, 5);
        let nodes = [b.hint_word(ar, 6), b.hint_word(ar, 7)];
        let sq = b.mul(p, p);
        b.assert_eq(sq, p);
        b.set_gate(Some(p));
        // Select: `bit = 1` swaps (10, 20), so the left output is 20.
        let ten = b.felt_const(FE::from(10u64));
        let twenty = b.felt_const(FE::from(20u64));
        let (l, _) = b.select(
            crate::lfm::builder::Bit(bit.addr()),
            ten.as_cell(),
            twenty.as_cell(),
        );
        b.assert_eq(crate::lfm::builder::Bit(l.addr()).as_felt(), twenty);
        // Pack into a hash input.
        let zero = b.felt_const(FE::zero());
        let w = b.pack_word([lane, zero, zero, zero]);
        let _ = b.b2_compress(
            crate::lfm::edsl::B2_OUTLEN,
            crate::lfm::builder::B2Cv::Iv,
            [
                crate::lfm::builder::B2Half::Lanes([w; 4]),
                crate::lfm::builder::B2Half::Lanes([w; 4]),
            ],
            128,
            true,
            false,
            false,
        );
        // Cap read at a computed index.
        let handle = b.cap_table(&nodes);
        let _ = b.cap_read_at(handle, index);
        // The read quotient.
        let three = b.felt_const(FE::from(3u64));
        let q = b.div(three, x);
        let back = b.mul(q, x);
        b.assert_eq(back, three);
        // A bounded segment of one half at a data length in {0, 4}.
        let _ = crate::lfm::route2_b2::b2_bounded_hash(&mut b, &[lane], len, &[0, 4], false);
        b.set_gate(None);
        let program = compile(b.finish());
        crate::lfm::validator::validate(&program).expect("a gated program is admissible");
        program
    }

    /// `[p, bit, lane, index, x, len]` and two cap nodes.
    fn kinds_run(program: &crate::lfm::compiler::LfmProgram, v: [u64; 6]) -> Result<(), String> {
        let mut arena: Vec<LfmWord> = v.iter().map(|&x| base_word(FE::from(x))).collect();
        arena.push(base_word(FE::from(11u64)));
        arena.push(base_word(FE::from(12u64)));
        execute(program, &[arena])
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    /// ★ fk-integ refusal lane, REALMASK gating rules (select, pack, cap read, the read quotient)
    /// and `B2Count::Word`. Present (`p = 1`): the honest witness executes and each kind's forged
    /// value is refused (a non-boolean select bit, a lane over `u32`, a cap index with no node, a
    /// zero divisor, a segment length outside its set). Absent (`p = 0`): the honest absent witness
    /// (the prover's zero words) executes, and so does each forged value, one at a time.
    /// `B2Count::Word` is the one exception: a length of `2^40` at `p = 0` is refused by the B2L
    /// counter's own range check (the forger's witness only; the zero witness passes, and nothing
    /// at an absent position reaches acceptance but its masked shares), so leaving it ungated
    /// costs no completeness and opens no forgery.
    /// Mutations (scratch, reverted): each gate removed in turn (`gated_bit`'s product, the
    /// pack lane's product, the cap index's product, the read quotient's divisor `b·p + 1 − p`)
    /// makes the matching absent case fail (`NonBooleanBit`, `NotU32Half`, `CapIndexOutOfRange`,
    /// `DivByZero` on the zero witness).
    #[test]
    fn every_gated_kind_is_todays_check_when_present_and_vacuous_when_absent() {
        let program = kinds_program();
        let run = |v: [u64; 6]| kinds_run(&program, v);
        let big = 1u64 << 40;
        run([1, 1, 7, 1, 3, 4]).expect("present, honest");
        for (what, v) in [
            ("a select bit of 2", [1, 2, 7, 1, 3, 4]),
            ("a select bit of 0", [1, 0, 7, 1, 3, 4]),
            ("a packed lane over u32", [1, 1, big, 1, 3, 4]),
            ("a cap index with no node", [1, 1, 7, 2, 3, 4]),
            ("a zero divisor", [1, 1, 7, 1, 0, 4]),
            ("a segment length outside its set", [1, 1, 7, 1, 3, 3]),
        ] {
            assert!(run(v).is_err(), "present: {what} executed");
        }
        run([0, 0, 0, 0, 0, 0]).expect("absent, the zero witness");
        for (what, v) in [
            ("a select bit of 5", [0, 5, 0, 0, 0, 0]),
            ("a packed lane over u32", [0, 0, big, 0, 0, 0]),
            ("a cap index with no node", [0, 0, 0, 9, 0, 0]),
            ("a zero divisor", [0, 0, 0, 0, 0, 0]),
            ("a segment length outside its set", [0, 0, 0, 0, 0, 3]),
        ] {
            run(v).unwrap_or_else(|e| panic!("absent: {what} refused: {e}"));
        }
        let e = run([0, 0, 0, 0, 0, big]).expect_err("the B2L counter's range check");
        assert!(e.contains("B2lBadCounter"), "{e}");
        assert!(run([2, 1, 7, 1, 3, 4]).is_err(), "a presence of 2");
    }

    /// ONE program: an ungated share `(n1, d1)` and a gated position's share `(n2, d2)` masked by
    /// [`crate::lfm::whir_block::mask_shares`], summed as fractions (the tail's sum) and the sum
    /// asserted equal to a hinted expectation. Arena: `p, n1, d1, n2, d2, want` (extension words).
    fn shares_program() -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let ar = b.declare_arena(6);
        let p = b.hint_felt(ar, 0);
        let e = |b: &mut LfmBuilder, i| b.hint_word(ar, i).as_ext();
        let (n1, d1, n2, d2, want) = (
            e(&mut b, 1),
            e(&mut b, 2),
            e(&mut b, 3),
            e(&mut b, 4),
            e(&mut b, 5),
        );
        let sq = b.mul(p, p);
        b.assert_eq(sq, p);
        let masked = crate::lfm::whir_block::mask_shares(&mut b, p, vec![(n2, d2)]);
        let (n2, d2) = masked[0];
        let x = b.emul(n1, d2);
        let y = b.emul(n2, d1);
        let num = b.eadd(x, y);
        let den = b.emul(d1, d2);
        let one = b.ext_const(&FEE::one());
        let inv = b.ediv(one, den);
        let sum = b.emul(num, inv);
        b.assert_eq_ext(sum, want);
        let program = compile(b.finish());
        crate::lfm::validator::validate(&program).expect("admissible");
        program
    }

    /// ★ fk-integ refusal lane, REALMASK share mask `(p·n, p·d + 1 − p)`. Present: the tail's sum is
    /// `n1/d1 + n2/d2`, and claiming the position's share absent from it (`want = n1/d1`) is
    /// refused. Absent: whatever the position's witness (honest zeros, a forged nonzero numerator,
    /// a zero or a `-1` denominator) the sum is `n1/d1`, and a forged share's contribution claimed
    /// (`want = n1/d1 + n2/d2`) is refused. Mutations (scratch, reverted): `n` unmasked lets the
    /// forged numerator reach the sum; `1 − p` dropped makes the honest zero denominator fail;
    /// `d` unmasked makes the `-1` denominator fail.
    #[test]
    fn the_share_mask_is_the_share_when_present_and_zero_over_one_when_absent() {
        let program = shares_program();
        let run = |p: u64, n2: FEE, d2: FEE, want: FEE| {
            let (n1, d1) = (ext_value(1), ext_value(2));
            let arena: Vec<LfmWord> = [
                base_word(FE::from(p)),
                ext_word(&n1),
                ext_word(&d1),
                ext_word(&n2),
                ext_word(&d2),
                ext_word(&want),
            ]
            .to_vec();
            execute(&program, &[arena]).is_ok()
        };
        let (n1, d1, n2, d2) = (ext_value(1), ext_value(2), ext_value(3), ext_value(4));
        let alone = n1 * d1.inv().unwrap();
        let both = alone + n2 * d2.inv().unwrap();
        assert!(run(1, n2, d2, both), "present, the honest sum");
        assert!(
            !run(1, n2, d2, alone),
            "present, the share dropped from the sum"
        );
        let z = FEE::zero();
        assert!(run(0, z, z, alone), "absent, the zero witness");
        assert!(run(0, n2, z, alone), "absent, a forged numerator over zero");
        assert!(run(0, n2, d2, alone), "absent, a forged share");
        assert!(run(0, n2, -FEE::one(), alone), "absent, a -1 denominator");
        assert!(!run(0, n2, d2, both), "absent, a forged share counted");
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
            fourth |=
                EXT_DEGREE == 4 && got.iter().any(|e| e.value()[EXT_DEGREE - 1] != FE::zero());
        }
        assert!(EXT_DEGREE != 4 || fourth, "the fourth coordinate is drawn");
    }
}

// ============================ step 4: the openings ============================

mod openings {
    use super::*;
    use crate::lfm::edsl::{NODE_HALVES, NODE_WORDS, WrapDigest};
    use crate::lfm::merkle_cap::{CAP_MUX_OVERRIDE, CapCells, CapMux};
    use crate::lfm::route2_open::{
        LeafMutation, R0_BLOCK, R0_MAX_POLYS, emit_round0_leaf, emit_round0_setup,
        emit_value_onehot,
    };
    use crate::lfm::word::{LfmWord, base_word};
    use crate::tables::types::GoldilocksField;
    use crypto::merkle_tree::traits::IsMerkleTreeBackend;

    /// Canonical felts, every one nonzero.
    fn felts(seed: u64, n: usize) -> Vec<u64> {
        (0..n as u64)
            .map(|i| {
                (seed.wrapping_add(i).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
                    % 0xFFFF_FFFF_0000_0001
            })
            .collect()
    }

    /// The native round-0 leaf of `t` live polynomials (the build's leaves: `whir_hash`).
    fn native(values: &[u64], t: usize) -> Vec<u8> {
        let live: Vec<FE> = values[..t * R0_BLOCK]
            .iter()
            .map(|&v| FE::from(v))
            .collect();
        if t == 1 {
            multilinear::whir_hash::WhirBackend::<GoldilocksField>::hash_data(&live).to_vec()
        } else {
            multilinear::whir_hash::joint_leaf(&live, t)
                .expect("a joint leaf")
                .to_vec()
        }
    }

    fn leaf_program(mutation: LeafMutation) -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let arena = b.declare_arena(1 + (R0_MAX_POLYS * R0_BLOCK) as u32);
        let t = b.hint_felt(arena, 0);
        let values: Vec<_> = (0..R0_MAX_POLYS * R0_BLOCK)
            .map(|i| b.hint_felt(arena, 1 + i as u32))
            .collect();
        let oh = emit_value_onehot(&mut b, t, &[1, 2, 3, 4]);
        let setup = emit_round0_setup(&mut b, &oh, mutation);
        let (d, _) = emit_round0_leaf(&mut b, &setup, &values, mutation);
        assert_eq!(d.len(), NODE_WORDS, "a node-width leaf");
        for &c in d.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    fn leaf_run(p: &crate::lfm::compiler::LfmProgram, t: usize, values: &[u64]) -> Vec<u8> {
        let words: Vec<LfmWord> = std::iter::once(t as u64)
            .chain(values.iter().copied())
            .map(|v| base_word(FE::from(v)))
            .collect();
        let exec = execute(p, &[words]).expect("executes");
        let bytes: Vec<u8> = exec
            .public_words
            .iter()
            .flat_map(|(_, w)| w.iter().map(|x| x.canonical() as u32))
            .flat_map(u32::to_le_bytes)
            .collect();
        bytes
    }

    /// ★ Step 4 (leaves): one program's round-0 leaf at every live count `t = 1..=4` (a cell) is
    /// the build's native leaf (the singleton at `t = 1`; under BLAKE2b the joint leaf's 64-byte
    /// prefix is half of its first 128-byte block, every counter a program constant) with junk in
    /// the dead blocks; a 40-byte leaf's last bytes are hash output and its padding lanes zero.
    /// The last live value moves the leaf; interior finals (no final flag) are another hash.
    #[test]
    fn a_round0_leaf_at_a_data_count_is_the_native_leaf() {
        let honest = leaf_program(LeafMutation::Honest);
        let interior = leaf_program(LeafMutation::InteriorFinal);
        for t in 1..=R0_MAX_POLYS {
            let values = felts(0xB0 + t as u64, R0_MAX_POLYS * R0_BLOCK);
            let want = native(&values, t);
            let got = leaf_run(&honest, t, &values);
            assert_eq!(got[..want.len()], want[..], "t {t}: the native leaf");
            assert!(
                got[want.len()..].iter().all(|&x| x == 0),
                "t {t}: padding lanes"
            );
            let mut moved = values.clone();
            moved[t * R0_BLOCK - 1] ^= 2;
            assert_ne!(
                leaf_run(&honest, t, &moved)[..want.len()],
                want[..],
                "t {t}: last value"
            );
            assert_ne!(
                leaf_run(&interior, t, &values)[..want.len()],
                want[..],
                "t {t}: finals"
            );
        }
    }

    /// The final round's grind bits in the test (any of 1..=64; small so the host finds a nonce).
    const GRIND: u8 = 3;
    /// The final positions' bits in the test.
    const WIDTH: usize = 20;

    /// ONE program for every admitted `L`: a post-squeeze transcript, the final message of
    /// `L` values (a cell; junk past it), the work check and the query squeeze, two positions and
    /// a draw. Published: the work seed's words, the positions' bits, the draw.
    fn final_program() -> crate::lfm::compiler::LfmProgram {
        use crate::lfm::route2_open::{FINAL_MAX_VALUES, FinalMutation, emit_final_hash};
        let mut b = builder();
        let a = b.declare_arena(2 + FINAL_MAX_VALUES as u32);
        let l = b.hint_felt(a, 0);
        let nonce = b.hint_felt(a, 1);
        let values: Vec<_> = (0..FINAL_MAX_VALUES as u32)
            .map(|i| b.hint_word(a, 2 + i).as_ext())
            .collect();
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"route2 160 final");
        let _ = t.sample_ext(&mut b);
        let l_onehot = emit_value_onehot(&mut b, l, &[64, 128, 256, 512]);
        let (seed, _) = emit_final_hash(
            &mut b,
            &mut t,
            &values,
            &l_onehot,
            nonce,
            GRIND,
            FinalMutation::Honest,
        );
        for &c in seed.cells() {
            b.public(c);
        }
        for _ in 0..2 {
            for bit in t.sample_u64_pow2(&mut b, WIDTH) {
                b.public(bit.as_cell());
            }
        }
        let e = t.sample_ext(&mut b);
        b.public(e.as_cell());
        compile(b.finish())
    }

    /// ★ Step 4 (the final hash): the final message at every admitted `L` (a cell; 40 + 32L
    /// bytes at 160 bits, its last block's counter a constant a case) gives the host's work seed
    /// (`state()`'s 32 bytes), and after the nonce the host's positions and next draw: the query
    /// squeeze's carried tail and reversal resume the native sponge.
    #[test]
    fn the_final_hash_at_a_data_length_is_the_hosts() {
        use crate::lfm::word::word_as_ext;
        let program = final_program();
        crate::lfm::validator::validate(&program).expect("admissible");
        for l in [64usize, 128, 256, 512] {
            let values: Vec<FEE> = (0..512u64).map(|i| ext_value(1000 + i)).collect();
            let mut h = multilinear::whir_hash::whir_sponge();
            h.append_bytes(b"route2 160 final");
            let _: FEE = h.sample_field_element();
            for v in &values[..l] {
                h.append_field_element(v);
            }
            let seed = h.state();
            let nonce = crypto::grinding::generate_nonce_smallest::<
                multilinear::whir_hash::GrindingDigest,
            >(&seed, GRIND)
            .expect("a nonce");
            h.append_bytes(&nonce.to_be_bytes());
            let q: Vec<u64> = (0..2).map(|_| h.sample_u64(1 << WIDTH)).collect();
            let e: FEE = h.sample_field_element();

            let mut words: Vec<LfmWord> =
                vec![base_word(FE::from(l as u64)), base_word(FE::from(nonce))];
            words.extend(values.iter().map(crate::lfm::word::ext_word));
            let exec = execute(&program, &[words]).unwrap_or_else(|err| panic!("L {l}: {err:?}"));
            let pubs: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
            let got_seed: Vec<u8> = pubs[..2]
                .iter()
                .flat_map(|w| w.iter().map(|x| x.canonical() as u32))
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(got_seed, seed.to_vec(), "L {l}: the work seed");
            for (k, want) in q.iter().enumerate() {
                let got = (0..WIDTH).fold(0u64, |acc, i| {
                    acc | (pubs[2 + WIDTH * k + i][0].canonical() << i)
                });
                assert_eq!(got, *want, "L {l}: position {k}");
            }
            assert_eq!(
                word_as_ext(&pubs[2 + 2 * WIDTH]),
                Some(e),
                "L {l}: the draw after"
            );
        }
    }

    /// A cap check at a computed index under a gate, on hinted nodes (the cap's root is its own:
    /// the test is the node comparison): arena = cap nodes, the walked node, the index, the gate.
    fn cap_program(c: usize) -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let n = 1usize << c;
        let words = (n + 1) * NODE_WORDS + 2;
        let a = b.declare_arena(words as u32);
        let mut at = 0u32;
        let mut digest = |b: &mut LfmBuilder| {
            let cells: Vec<Cell> = (0..NODE_WORDS)
                .map(|_| {
                    at += 1;
                    b.hint_word(a, at - 1)
                })
                .collect();
            WrapDigest::from_cells(&cells)
        };
        let cap: Vec<WrapDigest> = (0..n).map(|_| digest(&mut b)).collect();
        let walked = digest(&mut b);
        let index = b.hint_felt(a, at);
        let gate = b.hint_felt(a, at + 1);
        let root = crate::lfm::edsl::wrap_merkle_tree_root(&mut b, &cap);
        let lanes: Vec<[crate::lfm::builder::Felt; 4]> =
            root.iter().map(|w| b.unpack(*w)).collect();
        let cells = CapCells::authenticate_at(&mut b, &cap, c, &lanes);
        cells.verify_walked_at(
            &mut b,
            walked,
            index,
            Some(crate::lfm::builder::Bit(gate.addr())),
        );
        compile(b.finish())
    }

    /// D-160-FV-LEVERS piece 2: a cap check from the index's bits (round 0's form) on hinted nodes,
    /// through the Plain mux or (`indexed`) the per-word tables: arena = cap nodes, the walked
    /// node, the index.
    fn r0_cap_program(c: usize, indexed: bool) -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let n = 1usize << c;
        let words = (n + 1) * NODE_WORDS + 1;
        let a = b.declare_arena(words as u32);
        let mut at = 0u32;
        let mut digest = |b: &mut LfmBuilder| {
            let cells: Vec<Cell> = (0..NODE_WORDS)
                .map(|_| {
                    at += 1;
                    b.hint_word(a, at - 1)
                })
                .collect();
            WrapDigest::from_cells(&cells)
        };
        let cap: Vec<WrapDigest> = (0..n).map(|_| digest(&mut b)).collect();
        let walked = digest(&mut b);
        let index = b.hint_felt(a, at);
        let bits = b.bit_dec(index, c);
        let root = crate::lfm::edsl::wrap_merkle_tree_root(&mut b, &cap);
        let lanes: Vec<[crate::lfm::builder::Felt; 4]> =
            root.iter().map(|w| b.unpack(*w)).collect();
        let mut cells = CapCells::authenticate_at(&mut b, &cap, c, &lanes);
        if indexed {
            cells = cells.with_word_tables(&mut b);
        }
        cells.verify_walked(&mut b, walked, &bits);
        compile(b.finish())
    }

    /// ★ D-160-FV-LEVERS piece 2: round 0's per-word cap tables check the walked node exactly as
    /// the Plain mux does, at round 0's log-8 cap. The honest node at its index executes; a walked
    /// node off in its last `u32` lane or (40 bytes) a padding lane is refused, and so is the
    /// honest node read at another index. The indexed program reads three tables (one
    /// `CapTable` a word position, three `CapRead`s) and no longer muxes the cap.
    #[test]
    fn round_zero_word_tables_check_the_node_as_the_plain_mux() {
        use crate::lfm::instr::Instr;
        CAP_MUX_OVERRIDE.with(|m| m.set(Some(CapMux::Plain)));
        let c = 8usize;
        let cap: Vec<Vec<LfmWord>> = (0..1u64 << c).map(|i| node(3000 + i)).collect();
        let idx = 201usize;
        for indexed in [false, true] {
            let program = r0_cap_program(c, indexed);
            crate::lfm::validator::validate(&program).expect("admissible");
            let count = |f: fn(&Instr) -> bool| program.instrs.iter().filter(|i| f(i)).count();
            let tables = count(|i| matches!(i, Instr::CapTable(_)));
            let reads = count(|i| matches!(i, Instr::CapRead { .. }));
            let selects = count(|i| matches!(i, Instr::Select { .. } | Instr::Mux { .. }));
            if indexed && NODE_WORDS == 3 {
                assert_eq!((tables, reads), (3, 3), "three word tables, three reads");
            } else {
                assert_eq!((tables, reads), (0, 0), "the Plain mux");
            }
            println!("R0CAP indexed={indexed}: tables {tables} reads {reads} selects {selects}");
            let run = |walked: &[LfmWord], at: usize| {
                let mut words: Vec<LfmWord> = cap.iter().flatten().copied().collect();
                words.extend_from_slice(walked);
                words.push(base_word(FE::from(at as u64)));
                execute(&program, &[words]).map(|_| ())
            };
            let honest = cap[idx].clone();
            run(&honest, idx).expect("the honest node at its index");
            assert!(run(&honest, idx + 1).is_err(), "{indexed}: another index");
            assert!(
                run(&honest, idx ^ 0x80).is_err(),
                "{indexed}: the top bit flipped"
            );
            let mut last = honest.clone();
            let (w, l) = ((NODE_HALVES - 1) / 4, (NODE_HALVES - 1) % 4);
            last[w][l] = FE::from(last[w][l].canonical() ^ 1);
            assert!(run(&last, idx).is_err(), "{indexed}: the last lane");
            let mut first = honest.clone();
            first[0][0] = FE::from(first[0][0].canonical() ^ 1);
            assert!(run(&first, idx).is_err(), "{indexed}: the first lane");
            if !NODE_HALVES.is_multiple_of(4) {
                let mut pad = honest.clone();
                pad[NODE_WORDS - 1][3] = FE::from(1u64);
                assert!(run(&pad, idx).is_err(), "{indexed}: a padding lane");
            }
        }
        CAP_MUX_OVERRIDE.with(|m| m.set(None));
    }

    /// A node's words: `NODE_HALVES` `u32` lanes from `seed`, the padding lanes zero.
    fn node(seed: u64) -> Vec<LfmWord> {
        (0..NODE_WORDS)
            .map(|w| {
                core::array::from_fn(|l| {
                    let i = 4 * w + l;
                    if i < NODE_HALVES {
                        FE::from(
                            seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64) & 0xFFFF_FFFF,
                        )
                    } else {
                        FE::zero()
                    }
                })
            })
            .collect()
    }

    /// ★ Step 4 (caps): the cap check of a computed index under a gate compares every `u32`
    /// lane of the node, at a log-7 cap (round 1's at 160 bits). A walked node equal to the cap
    /// node at the index executes; one differing only in its LAST lane (a 40-byte node's byte 39)
    /// or, at 40 bytes, in a padding lane is refused where the gate is live and executes where it
    /// is inert.
    #[test]
    fn a_gated_cap_check_is_lane_exact_on_live_sites_only() {
        CAP_MUX_OVERRIDE.with(|m| m.set(Some(CapMux::Plain)));
        let c = 7usize;
        let program = cap_program(c);
        crate::lfm::validator::validate(&program).expect("admissible");
        let cap: Vec<Vec<LfmWord>> = (0..1u64 << c).map(|i| node(1000 + i)).collect();
        let idx = 77usize;
        let run = |walked: &[LfmWord], gate: u64| {
            let mut words: Vec<LfmWord> = cap.iter().flatten().copied().collect();
            words.extend_from_slice(walked);
            words.push(base_word(FE::from(idx as u64)));
            words.push(base_word(FE::from(gate)));
            execute(&program, &[words]).map(|_| ())
        };
        let honest = cap[idx].clone();
        run(&honest, 1).expect("the honest node");
        let mut last = honest.clone();
        let (w, l) = ((NODE_HALVES - 1) / 4, (NODE_HALVES - 1) % 4);
        last[w][l] = FE::from(last[w][l].canonical() ^ 1);
        assert!(run(&last, 1).is_err(), "the last lane on a live site");
        run(&last, 0).expect("an inert site checks nothing");
        if !NODE_HALVES.is_multiple_of(4) {
            let mut pad = honest.clone();
            pad[NODE_WORDS - 1][3] = FE::from(1u64);
            assert!(run(&pad, 1).is_err(), "a padding lane on a live site");
            run(&pad, 0).expect("an inert site checks nothing");
        }
        CAP_MUX_OVERRIDE.with(|m| m.set(None));
    }
}
