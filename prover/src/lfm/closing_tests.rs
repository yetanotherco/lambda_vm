//! PoC (G2, never merged): a level under the closing binding
//! ([`WlfmPrep::Closing`]) on the lean fixture program: it proves, verifies
//! natively, and its leg executes in-guest over its proof; a prefix value
//! changed before or after the closing absorb, or a point coordinate changed
//! before it or in it only, is refused natively, and a
//! changed word of the closing opening is refused in-guest.
#![allow(
    clippy::cloned_ref_to_slice_refs,
    reason = "tests: one-element slices kept as written"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]

use super::executor::execute;
use super::wlfm::{
    ClosingTamper, DigestedTable, WlfmLevers, WlfmPrep, WlfmRate, build_wlfm_under, closing_absorb,
    poc_closing_probe, prove_wlfm, test_format, verify_wlfm,
};
use super::wlfm_leg::{WlfmChild, wlfm_leg_arena, wlfm_leg_closing, wlfm_leg_program};
use crate::tables::types::FE;
use crate::tables::types::GoldilocksExtension;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::element::FieldElement;

#[test]
fn a_closing_level_round_trips_and_refuses_a_changed_prefix_value() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let build = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::with_prep(WlfmPrep::Closing),
        true,
    )
    .expect("the lean fixture builds under the closing binding");
    let a = &build.artifacts;
    assert_eq!(a.stacks.len(), 1, "one closing stack");
    assert_eq!(a.stacks[0].group, a.sizes.len(), "on the closing fork");
    assert!(a.derived_roots().is_empty(), "the roots block absorbs none");
    let proof = prove_wlfm(&program, &build, &[]).expect("proves");
    assert_eq!(proof.prepared.len(), 1, "one closing opening");
    verify_wlfm(a, &proof, &proof.public_words).expect("verifies natively");
    poc_closing_probe(a, &proof, ClosingTamper::None).expect("the honest probe accepts");
    // Values (opening-checked), then points: `PointInAbsorbOnly` leaves the
    // opening honest, so it is refused only through the closing absorb's
    // point absorb (the mutation test for that absorb).
    for tamper in [
        ClosingTamper::BeforeAbsorb,
        ClosingTamper::AfterAbsorb,
        ClosingTamper::PointBeforeAbsorb,
        ClosingTamper::PointInAbsorbOnly,
    ] {
        let refused = poc_closing_probe(a, &proof, tamper);
        assert!(refused.is_err(), "{tamper:?} accepted");
    }
    // A Stacked identity is not a Closing one.
    let stacked = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::DEFAULT,
        true,
    )
    .expect("builds stacked");
    assert_ne!(stacked.artifacts.program_id, a.program_id);

    // In-guest: the leg over the closing child executes over its proof.
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits");
    let arena = wlfm_leg_arena(&child, &proof).expect("the arena builds");
    execute(&leg, &[arena.clone()]).expect("the leg accepts the honest proof");
    // One word of the closing opening changed: refused.
    let closing = wlfm_leg_closing(&child, &proof.prepared[0]).expect("closing words");
    let at = arena.len() - closing.len() + closing.len() / 2;
    let mut bad = arena;
    bad[at][0] += FE::one();
    assert!(
        execute(&leg, &[bad]).is_err(),
        "the leg accepted a changed closing word"
    );
}

/// The closing fork binds every input of `closing_absorb`: one point
/// coordinate, one prefix value, a table index, a height, a count or the group
/// count changed each give another fork state.
#[test]
fn the_closing_absorb_binds_points_values_heads_and_group_count() {
    type X = FieldElement<GoldilocksExtension>;
    let x = |v: u64| X::from(v);
    let mut post = multilinear::whir_hash::whir_sponge();
    post.append_bytes(b"post-roots");
    let points: Vec<Vec<X>> = vec![vec![x(1), x(2), x(3)], vec![x(4), x(5)]];
    let values: Vec<Vec<X>> = vec![vec![x(10), x(11)], vec![x(12), x(13), x(14)]];
    let state =
        |groups: usize, tables: &[DigestedTable<'_>]| closing_absorb(&post, groups, tables).state();
    let honest = || -> Vec<DigestedTable<'_>> {
        vec![
            DigestedTable {
                table: 0,
                num_vars: 3,
                point: &points[0],
                values: &values[0],
            },
            DigestedTable {
                table: 2,
                num_vars: 2,
                point: &points[1],
                values: &values[1],
            },
        ]
    };
    let base = state(4, &honest());
    assert_eq!(base, state(4, &honest()), "deterministic");

    let point = vec![x(4), x(6)];
    let value = vec![x(12), x(13), x(15)];
    let longer = vec![x(12), x(13), x(14), x(0)];
    let mut cases: Vec<(&str, Vec<DigestedTable<'_>>)> = Vec::new();
    let mut t = honest();
    t[1].point = &point;
    cases.push(("a point coordinate", t));
    let mut t = honest();
    t[1].values = &value;
    cases.push(("a prefix value", t));
    let mut t = honest();
    t[1].table = 1;
    cases.push(("a table index", t));
    let mut t = honest();
    t[1].num_vars = 3;
    cases.push(("a height", t));
    let mut t = honest();
    t[1].values = &longer;
    cases.push(("a count", t));
    for (what, tables) in &cases {
        assert_ne!(state(4, tables), base, "{what} changed, same closing fork");
    }
    assert_ne!(
        state(5, &honest()),
        base,
        "the group count changed, same closing fork"
    );
}

/// ★ Route 2, C2b: a catalog leg (`LegCatalog`, default off) over the closing
/// child takes its program id and closing roots as cells of an entry arena,
/// proves the entry a member of R1 and verifies the child with those same
/// cells: the honest entry executes and publishes what the constant leg does;
/// the program is the same for another id and other roots (one program for
/// every entry of these shapes). Refused: a foreign entry with its own valid
/// path, the right entry at a wrong index, a changed sibling, a non-boolean
/// index bit, a changed closing root or id (no member), and, in a catalog that
/// holds them, the changed root (the closing opening refuses) and the changed
/// id (the statement refuses).
#[test]
#[cfg(not(feature = "blake2b-320"))]
fn a_catalog_leg_verifies_its_entry_and_refuses_another() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    // The closing child (route 2's), then a stacked one (its roots in the
    // roots block and on each group's prepared stack).
    catalog_leg_case(WlfmPrep::Closing);
    catalog_leg_case(WlfmPrep::Stacked);
}

#[cfg(not(feature = "blake2b-320"))]
fn catalog_leg_case(prep: WlfmPrep) {
    use super::route2_catalog::{Catalog, Entry, leaf_of};
    use super::wlfm_leg::{LegCatalog, leg_catalog_arena, leg_entry_of, wlfm_leg_program_catalog};
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let build = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::with_prep(prep),
        true,
    )
    .expect("the lean fixture builds");
    let a = &build.artifacts;
    let proof = prove_wlfm(&program, &build, &[]).expect("proves");
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    const TAG: u64 = 2;
    const AT: usize = 5;
    let mine = leg_entry_of(a);
    assert!(
        !mine.roots.is_empty(),
        "{prep:?}: the child has prepared roots"
    );
    let fake = |i: usize| Entry {
        id: core::array::from_fn(|j| (i * 37 + j) as u8),
        roots: (0..mine.roots.len())
            .map(|r| core::array::from_fn(|j| (i * 11 + r * 5 + j) as u8 ^ 0xA5))
            .collect(),
    };
    let catalog_with = |at: Entry| {
        let mut entries: Vec<Entry> = (0..13).map(fake).collect();
        entries[AT] = at;
        let leaves: Vec<[u8; 32]> = entries.iter().map(|e| leaf_of(TAG, e)).collect();
        (entries, Catalog::build(&leaves))
    };
    let (entries, cat) = catalog_with(mine.clone());
    let lc = LegCatalog {
        class_tag: TAG,
        r1: Some(cat.root()),
        depth: cat.depth(),
    };
    let leg = wlfm_leg_program_catalog(&child, &lc).expect("the catalog leg emits");
    let arena = wlfm_leg_arena(&child, &proof).expect("the arena builds");
    let honest = execute(
        &leg,
        &[arena.clone(), leg_catalog_arena(&mine, AT, &cat.path(AT))],
    )
    .expect("the catalog leg accepts its entry");
    let constant = wlfm_leg_program(&child).expect("the constant leg emits");
    let want = execute(&constant, &[arena.clone()]).expect("the constant leg accepts");
    assert_eq!(
        honest.public_words, want.public_words,
        "the same publics as the constant leg"
    );
    eprintln!(
        "C2b catalog leg {prep:?}: {} instructions (constant leg {}), depth {}, entry arena {} words",
        leg.instrs.len(),
        constant.instrs.len(),
        cat.depth(),
        leg_catalog_arena(&mine, AT, &cat.path(AT)).len()
    );
    // One program for every entry of these shapes.
    let mut other = child.clone();
    other.artifacts.program_id = [0x99; 32];
    for s in other.artifacts.stacks.iter_mut() {
        for r in s.roots.iter_mut() {
            r[0] ^= 1;
        }
    }
    let leg2 = wlfm_leg_program_catalog(&other, &lc).expect("emits");
    assert!(
        leg2.instrs == leg.instrs && leg2.arena_schema.lens == leg.arena_schema.lens,
        "the catalog leg depends on the entry"
    );
    let refused = |entry_arena: Vec<super::word::LfmWord>, what: &str| {
        assert!(
            execute(&leg, &[arena.clone(), entry_arena]).is_err(),
            "{what}: accepted"
        );
    };
    refused(
        leg_catalog_arena(&entries[3], 3, &cat.path(3)),
        "a foreign entry with its own path",
    );
    refused(
        leg_catalog_arena(&mine, AT ^ 1, &cat.path(AT)),
        "the entry at a wrong index",
    );
    let mut bad = leg_catalog_arena(&mine, AT, &cat.path(AT));
    let n = bad.len();
    bad[n - 1][0] += FE::one();
    refused(bad, "a changed sibling");
    let mut bad = leg_catalog_arena(&mine, AT, &cat.path(AT));
    let bit = 2 + 2 * mine.roots.len();
    bad[bit][0] = FE::from(2u64);
    refused(bad, "a non-boolean index bit");
    let mut alt_root = mine.clone();
    alt_root.roots[0][0] ^= 1;
    refused(
        leg_catalog_arena(&alt_root, AT, &cat.path(AT)),
        "a changed closing root",
    );
    let mut alt_id = mine.clone();
    alt_id.id[0] ^= 1;
    refused(
        leg_catalog_arena(&alt_id, AT, &cat.path(AT)),
        "a changed id",
    );
    // In a catalog that holds them, membership passes: the opening and the
    // statement are what refuse.
    for (alt, what) in [
        (alt_root, "a member's changed root"),
        (alt_id, "a member's changed id"),
    ] {
        let (_, cat2) = catalog_with(alt.clone());
        let lc2 = LegCatalog {
            class_tag: TAG,
            r1: Some(cat2.root()),
            depth: cat2.depth(),
        };
        let leg_alt = wlfm_leg_program_catalog(&child, &lc2).expect("emits");
        assert!(
            execute(
                &leg_alt,
                &[arena.clone(), leg_catalog_arena(&alt, AT, &cat2.path(AT))]
            )
            .is_err(),
            "{what}: accepted"
        );
        // The honest entry is not a member of that catalog.
        assert!(
            execute(
                &leg_alt,
                &[arena.clone(), leg_catalog_arena(&mine, AT, &cat.path(AT))]
            )
            .is_err(),
            "{what}: the honest entry under another R1"
        );
    }
}

/// Closing chain piece 2 (the closing binding out of PoC status; review R-G2 L1, L2, L4): the
/// lean fixture under the FIXED chain's level-1 levers (`ChainKind::FixedClosing`: closing, the
/// route-2 keyed cuts) proves, verifies natively and its leg executes; every closing table's
/// prefix is its first `count` columns (L1, `check_closing_prefix`, now asserted on both sides);
/// and a caller that skips the closing check is refused by name at the block check (L2).
#[test]
fn the_fixed_chains_closing_level_round_trips_and_the_block_check_needs_its_closing_check() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::levels::{ChainKind, DEFAULT_BLOCK_LAST, level_cuts, levers_bound};
    use super::wlfm::CLOSING_CHECK_SKIPPED_FOR_TEST;
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let levers = levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false);
    assert_eq!(levers.prep, WlfmPrep::Closing);
    assert_eq!(levers.cuts, level_cuts(1), "the route-2 keyed cuts");
    let build = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        levers,
        true,
    )
    .expect("the lean fixture builds under the fixed chain's level-1 levers");
    let a = &build.artifacts;
    let proof = prove_wlfm(&program, &build, &[]).expect("proves");
    verify_wlfm(a, &proof, &proof.public_words).expect("verifies natively");
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits (its closing prefix checked)");
    let arena = wlfm_leg_arena(&child, &proof).expect("the arena builds");
    execute(&leg, &[arena]).expect("the leg accepts the honest proof");
    // L2: the same honest proof, with the closing branch telling the block check that no closing
    // check follows: refused by name.
    CLOSING_CHECK_SKIPPED_FOR_TEST.with(|c| c.set(true));
    let skipped = verify_wlfm(a, &proof, &proof.public_words);
    CLOSING_CHECK_SKIPPED_FOR_TEST.with(|c| c.set(false));
    let e = skipped.expect_err("a closing level without its closing check");
    assert!(e.contains("without its closing check"), "{e}");
    verify_wlfm(a, &proof, &proof.public_words).expect("and verifies again with it");
}

/// Closing chain piece 3 (laptop half): the fixed chain's level 1 (the lean fixture under
/// `ChainKind::FixedClosing`'s levers) with a FORGED statement (word 0 claimed and absorbed one
/// more than the trace published): refused natively, and the parent's leg refuses it in-guest.
/// The honest proof under one changed word is refused too. The mutant: the leg without its bus
/// closure (`Fault::SkipClosure`) ACCEPTS the forged word, so the closure is what refuses it. And
/// the fixed chain proves on one card only, by name.
#[test]
fn the_fixed_chains_leg_refuses_a_forged_word_and_only_its_closure_does() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::levels::{ChainKind, DEFAULT_BLOCK_LAST, fixed_on_one_card, levers_bound};
    use super::wlfm::FORGE_PUBLIC_WORD_FOR_TEST;
    use super::wlfm_leg::faults::{Fault, set};
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let build = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false),
        true,
    )
    .expect("the lean fixture builds under the fixed chain's level-1 levers");
    let a = &build.artifacts;
    let honest = prove_wlfm(&program, &build, &[]).expect("proves");
    verify_wlfm(a, &honest, &honest.public_words).expect("the honest proof verifies");
    let mut changed = honest.public_words.clone();
    changed[0].1[0] += FE::one();
    assert!(
        verify_wlfm(a, &honest, &changed).is_err(),
        "the honest proof under one changed word"
    );
    FORGE_PUBLIC_WORD_FOR_TEST.with(|c| c.set(Some(0)));
    let forged = prove_wlfm(&program, &build, &[]);
    FORGE_PUBLIC_WORD_FOR_TEST.with(|c| c.set(None));
    let forged = forged.expect("the forged statement proves (the prover lies)");
    assert_eq!(
        forged.public_words, changed,
        "the forged proof claims the changed word"
    );
    assert!(
        verify_wlfm(a, &forged, &forged.public_words).is_err(),
        "natively, the forged word is refused"
    );
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: honest.public_words.len(),
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits");
    execute(&leg, &[wlfm_leg_arena(&child, &honest).expect("arena")])
        .expect("the leg accepts the honest proof");
    let forged_arena = wlfm_leg_arena(&child, &forged).expect("the forged arena builds");
    assert!(
        execute(&leg, &[forged_arena.clone()]).is_err(),
        "the leg accepted the forged word"
    );
    let skip = {
        let _f = set(Fault::SkipClosure);
        wlfm_leg_program(&child).expect("the mutant leg emits")
    };
    execute(&skip, &[forged_arena])
        .expect("the mutant (no closure) accepts the forged word: the closure is load-bearing");
    // One card only, by name.
    fixed_on_one_card(ChainKind::FixedClosing, false, false).expect("one card");
    for (indexed, split) in [(true, false), (false, true)] {
        let e = fixed_on_one_card(ChainKind::FixedClosing, indexed, split)
            .expect_err("the fixed chain on two cards");
        assert!(e.contains("one card only"), "{e}");
        fixed_on_one_card(
            ChainKind::Bound([1; multilinear::whir_hash::WHIR_DIGEST_BYTES]),
            indexed,
            split,
        )
        .expect("today's chain");
    }
}

/// Closing chain piece 3 (box CPU half): the fixed chain end to end on the lean fixture: level 1
/// closing, level 2 (the leg over it) closing, level 3 (the leg over level 2) evaluated, each
/// proved and verified natively; the child's words come out unchanged through the two legs; one
/// level-1 word changed is refused by the last level under the honest words.
#[test]
#[ignore = "proves two leg levels; box CPU"]
fn the_fixed_chain_proves_three_levels_closing_closing_evaluated() {
    use super::levels::{ChainKind, DEFAULT_BLOCK_LAST, levers_bound};
    let _fast = test_format::set(Some(2));
    let hasher = super::hash::HasherKind::Poseidon1W16;
    let last = DEFAULT_BLOCK_LAST;
    let program = super::b3l_wlfm_tests::honest();
    let mut builds = vec![
        build_wlfm_under(
            &program,
            hasher,
            WlfmRate::Two,
            levers_bound(last, ChainKind::FixedClosing, 1, false),
            true,
        )
        .expect("level 1 builds"),
    ];
    let mut proofs = vec![prove_wlfm(&program, &builds[0], &[]).expect("level 1 proves")];
    for index in 2..=3usize {
        let (cb, cp) = (&builds[index - 2], &proofs[index - 2]);
        let kind = ChainKind::after(&cb.artifacts);
        assert_eq!(
            kind,
            ChainKind::FixedClosing,
            "level {index}: above a closing level"
        );
        let child = WlfmChild {
            artifacts: cb.artifacts.without_columns(),
            num_public_words: cp.public_words.len(),
            cap_mux: None,
        };
        let leg = wlfm_leg_program(&child).expect("the leg emits");
        let arena = wlfm_leg_arena(&child, cp).expect("the arena builds");
        let build = build_wlfm_under(
            &leg,
            hasher,
            WlfmRate::Two,
            levers_bound(last, kind, index, index == 3),
            true,
        )
        .unwrap_or_else(|e| panic!("level {index} builds: {e}"));
        let want = if index == 3 {
            WlfmPrep::Evaluated
        } else {
            WlfmPrep::Closing
        };
        assert_eq!(build.artifacts.prep, want, "level {index}'s binding");
        let proof = prove_wlfm(&leg, &build, &[arena])
            .unwrap_or_else(|e| panic!("level {index} proves: {e}"));
        builds.push(build);
        proofs.push(proof);
    }
    for (k, (b, p)) in builds.iter().zip(&proofs).enumerate() {
        verify_wlfm(&b.artifacts, p, &p.public_words)
            .unwrap_or_else(|e| panic!("level {} verifies: {e}", k + 1));
        println!(
            "FIXED3 level {}: {:?} · {} words · {} groups",
            k + 1,
            b.artifacts.prep,
            p.public_words.len(),
            b.artifacts.sizes.len()
        );
    }
    let words = |p: &super::wlfm::WlfmProof| -> Vec<super::word::LfmWord> {
        p.public_words.iter().map(|(_, w)| *w).collect()
    };
    let w1 = words(&proofs[0]);
    for k in 1..3 {
        assert_eq!(
            words(&proofs[k])[..w1.len()],
            w1[..],
            "level {}: the child's words unchanged",
            k + 1
        );
    }
    let mut changed = proofs[2].public_words.clone();
    changed[0].1[0] += FE::one();
    assert!(
        verify_wlfm(&builds[2].artifacts, &proofs[2], &changed).is_err(),
        "the last level under one changed level-1 word"
    );
}

/// The lean fixture's build under the fixed chain's level-1 levers (closing).
fn fixed_closing_build(program: &super::compiler::LfmProgram) -> super::wlfm::WlfmBuild {
    use super::levels::{ChainKind, DEFAULT_BLOCK_LAST, levers_bound};
    build_wlfm_under(
        program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false),
        true,
    )
    .expect("the lean fixture builds under the fixed chain's level-1 levers")
}

/// F4 T6 (review R-ROUTE2-F4 MED-2, MED-3): a VALID execution of a twin program that differs
/// from the key's in one instruction (the last head's flags), proved against the honest
/// program's closing build with the prover's prefix check off. The argue accepts its own trace;
/// only the instruction prefix differs from the key's. Natively it is refused by the closing
/// opening, by name; in-guest the leg refuses it too, and the leg with its closing opening left
/// unchecked (`Fault::SkipClosingOpening`) ACCEPTS it: the closing piece is the leg's only check
/// of the prefix, since no group's stack holds it any more.
#[test]
fn f4_a_forged_instruction_is_refused_only_by_the_closing_opening() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::wlfm::prove_wlfm_traces;
    use super::wlfm_leg::faults::{Fault, set};
    let _fast = test_format::set(Some(2));
    let honest = super::b3l_wlfm_tests::honest();
    let twin =
        super::b3l_wlfm_tests::program(crypto::hash::blake3::chain::FLAGS_ONE_BLOCK as u8 ^ 0x10);
    let build = fixed_closing_build(&honest);
    let a = &build.artifacts;
    let filled = super::wlfm::execute_and_fill(&twin, &[], super::hash::HasherKind::Poseidon1W16)
        .expect("the twin program executes");
    let forged = prove_wlfm_traces(&build, filled, false).expect("the forger's prover");
    let e = verify_wlfm(a, &forged, &forged.public_words)
        .expect_err("a forged instruction column must be refused");
    println!("F4 FORGED INSTRUCTION (native): {e}");
    assert!(e.starts_with("the closing opening"), "{e}");
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: forged.public_words.len(),
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits");
    let arena = wlfm_leg_arena(&child, &forged).expect("the forged arena builds");
    let refused = execute(&leg, &[arena.clone()]);
    println!(
        "F4 FORGED INSTRUCTION (in-guest): {:?}",
        refused.as_ref().err()
    );
    assert!(refused.is_err(), "the leg accepted a forged instruction");
    let skip = {
        let _f = set(Fault::SkipClosingOpening);
        wlfm_leg_program(&child).expect("the mutant leg emits")
    };
    execute(&skip, &[arena]).expect(
        "the mutant (closing opening unchecked) accepts the forged instruction: the closing \
         piece is the only refusal",
    );
}

/// F4 T7, T8 and review LOW-1 on the lean fixture's closing build: the groups are cut on
/// the stacked shapes (`width - count`), and artifacts cut otherwise are refused by the frame by
/// name; every table with a prefix keeps a column in its group; the stacked shapes are the full
/// ones off a closing level; and the config is the one over the FULL shapes (no query override).
#[test]
fn f4_the_closing_level_cuts_on_stacked_shapes_and_sizes_its_config_on_full_ones() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::wlfm::{stacked_shapes, table_shapes, wlfm_config_levers, wlfm_group_polys};
    use stark::multilinear_block::block_groups;
    // LOW-1: no `test_format` override here, so the config is the production derivation.
    let program = super::b3l_wlfm_tests::honest();
    let build = fixed_closing_build(&program);
    let a = &build.artifacts;
    let airs = a.airs();
    let refs = airs.air_refs();
    let full = table_shapes(&refs, &a.table_num_vars);
    let stacked = a.stacked_shapes(&airs).expect("stacked shapes");
    assert_eq!(
        a.outside(),
        a.counts,
        "a closing level's outside counts are its AIRs'"
    );
    for (t, ((&(w, n), &(sw, sn)), &c)) in full.iter().zip(&stacked).zip(&a.counts).enumerate() {
        assert!(
            c < w,
            "table {t}: a prefix of {c} must leave a column of its {w}"
        );
        assert_eq!((sw, sn), (w - c, n), "table {t}");
    }
    let full_config =
        wlfm_config_levers(a.rate, &a.levers(), a.rounds, &full).expect("the full config");
    assert_eq!(
        a.config, full_config,
        "the config is sized over the FULL shapes"
    );
    let stacked_config =
        wlfm_config_levers(a.rate, &a.levers(), a.rounds, &stacked).expect("the stacked config");
    println!(
        "F4 CONFIG: full Q {} stack {:?} | stacked Q {} stack {:?} | differ {}",
        full_config.num_queries,
        full_config.format.stack,
        stacked_config.num_queries,
        stacked_config.format.stack,
        full_config != stacked_config
    );
    // Review LOW-2: the fixture must tell the two configs apart, or the assertion above is blind.
    assert_ne!(
        full_config, stacked_config,
        "the fixture must tell the two configs apart"
    );
    // T7: the cut is the stacked shapes'; artifacts cut on the full shapes (or any other cut)
    // are refused by the frame by name.
    let cap = a.config.format.stack;
    let stacked_cut = block_groups(&stacked, cap, wlfm_group_polys()).expect("the stacked cut");
    let full_cut = block_groups(&full, cap, wlfm_group_polys()).expect("the full cut");
    // Under the 160-bit suite the closing cut reads both shapes (`wlfm::CLOSING_CUT_FULL`: a
    // group's argue holds every column on the card); elsewhere the stacked shapes' alone.
    let want = super::wlfm::group_sizes(a.prep, &full, &a.counts, cap).expect("the cut");
    if !super::wlfm::CLOSING_CUT_FULL {
        assert_eq!(
            want, stacked_cut,
            "the default build cuts on the stacked shapes"
        );
    }
    assert_eq!(a.sizes, want, "the build cuts by the closing rule");
    println!("F4 CUT: stacked {stacked_cut:?} full {full_cut:?} rule {want:?}");
    let other = if full_cut != want {
        full_cut
    } else if stacked_cut != want {
        stacked_cut
    } else {
        // The fixture's two cuts agree: split the first group of two or more instead.
        let mut sizes = a.sizes.clone();
        let g = sizes
            .iter()
            .position(|&s| s >= 2)
            .expect("a group of two tables");
        sizes[g] -= 1;
        sizes.insert(g + 1, 1);
        sizes
    };
    let mut wrong = a.clone();
    wrong.sizes = other;
    let proof = {
        let _fast = test_format::set(Some(2));
        let fast = fixed_closing_build(&program);
        let proof = prove_wlfm(&program, &fast, &[]).expect("proves");
        let mut wrong_fast = fast.artifacts.clone();
        wrong_fast.sizes = wrong.sizes.clone();
        let e = verify_wlfm(&wrong_fast, &proof, &proof.public_words)
            .expect_err("artifacts cut otherwise");
        assert!(
            e.contains("the artifacts' groups are not their shapes'"),
            "{e}"
        );
        verify_wlfm(&fast.artifacts, &proof, &proof.public_words).expect("the honest artifacts");
        proof
    };
    let _ = proof;
    // T8: the rule's own cases.
    let shapes = [(5usize, 3usize), (4, 2), (2, 1)];
    assert_eq!(
        stacked_shapes(WlfmPrep::Closing, &shapes, &[2, 0, 1]).expect("keeps"),
        vec![(3, 3), (4, 2), (1, 1)]
    );
    for prep in [
        WlfmPrep::Stacked,
        WlfmPrep::Digested,
        WlfmPrep::Evaluated,
        WlfmPrep::EvaluatedBound,
    ] {
        assert_eq!(
            stacked_shapes(prep, &shapes, &[2, 0, 1]).expect("full"),
            shapes.to_vec(),
            "{prep:?}"
        );
    }
    let e = stacked_shapes(WlfmPrep::Closing, &shapes, &[2, 0, 2]).expect_err("count == width");
    assert!(e.contains("whole width"), "{e}");
    assert!(stacked_shapes(WlfmPrep::Closing, &shapes, &[2, 0]).is_err());
}

/// F4 T11 (review LOW-3): the lean fixture's closing identity, pinned as a literal. It moves with
/// the closing format (the identity's `CLOSING PREFIX ONCE` tail and the stacked cut; the closing
/// fork's tag is no input of the identity and has its own test, `f4_the_closing_fork_tag_is_v2`):
/// re-bless on purpose when the format moves, under both postures (production and
/// `test-security`, whose query counts differ).
#[test]
fn f4_the_lean_closing_identity_is_pinned() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    #[cfg(not(feature = "blake2b-320"))]
    const PRODUCTION: &str = "102e16fb25f26ecea68e55650c8d2870e83a2aea05fa8d11107b1d70faef6369";
    #[cfg(not(feature = "blake2b-320"))]
    const TEST: &str = "fd1cf27e09a62dd55077dde046a8f6e68d01ba8e68810370bf0f67b33dc109e9";
    // The 160-bit suite (blake2b-320, ext4, security-160): a 40-byte identity.
    #[cfg(feature = "blake2b-320")]
    const PRODUCTION: &str =
        "1f262a22f25dd2b4ef25bae2428c33daf5ab2d0f67055f68c124b372c45df3b1103dc613c3b79d04";
    #[cfg(feature = "blake2b-320")]
    const TEST: &str =
        "4968c5bb7b3bcf7807514fb367bfe11a5086a8e4b9895241ec00435c741dee0bd3774bb420d68fd3";
    let program = super::b3l_wlfm_tests::honest();
    let build = fixed_closing_build(&program);
    let id: String = build
        .artifacts
        .program_id
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("F4 CLOSING ID {id}");
    let want = if crate::security_posture::TEST_POSTURE {
        TEST
    } else {
        PRODUCTION
    };
    assert_eq!(id, want, "the lean fixture's closing identity moved");
}

/// Review LOW-1: a wrap is decided on the FULL shapes, the ones the last level (evaluated) stacks,
/// even when the level is prepared as a closing one (which stacks fewer columns); and the wrap's
/// post-condition ([`super::levels::check_wrap_shape`]) agrees with that decision at every
/// polynomial bound, and refuses a last level of more than one group by name.
#[test]
fn f4_a_wrap_is_decided_on_the_full_shapes_and_checked_on_the_last_level() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::levels::{check_wrap_shape, fits_wrap};
    use super::wlfm::{table_shapes, wlfm_group_polys};
    use stark::multilinear_block::block_groups;
    use stark::multilinear_table::global_layout;
    let program = super::b3l_wlfm_tests::honest();
    let build = fixed_closing_build(&program);
    let a = &build.artifacts;
    assert_eq!(a.prep, WlfmPrep::Closing);
    let airs = a.airs();
    let full = table_shapes(&airs.air_refs(), &a.table_num_vars);
    let stacked = a.stacked_shapes(&airs).expect("stacked shapes");
    let stack = a.config.format.stack;
    // The same level, evaluated: every column stacked, cut on the full shapes.
    let mut evaluated = a.clone();
    evaluated.prep = WlfmPrep::Evaluated;
    evaluated.sizes = block_groups(&full, stack, wlfm_group_polys()).expect("the full cut");
    let polys =
        |shapes: &[(usize, usize)]| global_layout(shapes, stack).expect("layout").num_polys();
    println!(
        "F4 WRAP: full {} polys in {} group(s), stacked {} polys",
        polys(&full),
        evaluated.sizes.len(),
        polys(&stacked)
    );
    for p in 1..=wlfm_group_polys() {
        let decided = fits_wrap(a, a.rate, p).expect("decides");
        let checked = check_wrap_shape(&evaluated, p);
        assert_eq!(decided, checked.is_ok(), "bound {p}: {checked:?}");
    }
    let mut split = evaluated.clone();
    let n = split.sizes.iter().sum::<usize>();
    assert!(n >= 2, "the fixture has two tables");
    split.sizes = vec![1, n - 1];
    let e = check_wrap_shape(&split, wlfm_group_polys()).expect_err("two groups");
    assert!(e.contains("not one group of at most"), "{e}");
}

/// Review LOW-1, on synthetic heights: a closing level whose FULL shapes need more polynomials
/// than the wrap allows while its stacked shapes (the instruction prefix left out) fit. The wrap is
/// decided on the full shapes, so `fits_wrap` says no; deciding on the stacked shapes (the earlier
/// rule) would say yes, and this test turns red. The same level, evaluated as one group, is refused
/// by the post-condition's polynomial arm. Shapes only: no proof.
#[test]
fn f4_a_wrap_refuses_a_level_whose_full_shapes_are_too_wide_on_synthetic_heights() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::levels::{check_wrap_shape, fits_wrap};
    use super::wlfm::{table_shapes, wlfm_config};
    use stark::multilinear_block::block_groups;
    use stark::multilinear_table::global_layout;
    const BOUND: usize = 2;
    let program = super::b3l_wlfm_tests::honest();
    let build = fixed_closing_build(&program);
    let a = &build.artifacts;
    assert_eq!(a.prep, WlfmPrep::Closing);
    let airs = a.airs();
    let n = a.table_num_vars.len();
    // The table whose prefix is the largest share of its width (on the lean fixture the wide
    // instruction table, 134 of 200 columns) is raised to `hp` variables and every other table to
    // `ho`, until the full widths need more than BOUND polynomials and the stacked ones fit in one
    // group of at most BOUND.
    let full_now = table_shapes(&airs.air_refs(), &a.table_num_vars);
    let tall = (0..n)
        .max_by(|&s, &t| (a.counts[s] * full_now[t].0).cmp(&(a.counts[t] * full_now[s].0)))
        .expect("tables");
    let mut found = None;
    'search: for hp in 1u8..=40 {
        for ho in 1u8..=hp {
            let mut c = a.clone();
            c.table_num_vars = (0..n).map(|t| if t == tall { hp } else { ho }).collect();
            let full = table_shapes(&airs.air_refs(), &c.table_num_vars);
            let stacked = c.stacked_shapes(&airs).expect("stacked shapes");
            let stack = wlfm_config(c.rate, &full).format.stack;
            let polys = |s: &[(usize, usize)]| global_layout(s, stack).expect("layout").num_polys();
            let one_group = block_groups(&stacked, stack, BOUND)
                .map(|g| g.as_slice() == [n])
                .unwrap_or(false);
            if polys(&full) > BOUND && polys(&stacked) <= BOUND && one_group {
                println!(
                    "F4 SYNTHETIC WRAP: table {tall} at 2^{hp}, the others at 2^{ho}: full {} \
                     polys, stacked {} polys",
                    polys(&full),
                    polys(&stacked)
                );
                found = Some((c, polys(&full)));
                break 'search;
            }
        }
    }
    let (closing, full_polys) = found.expect("synthetic heights where only the stacked shapes fit");
    assert!(
        !fits_wrap(&closing, closing.rate, BOUND).expect("decides"),
        "the wrap is decided on the full shapes, which need {full_polys} polynomials"
    );
    // The same level evaluated, as the last level is: every column stacked, one group.
    let mut evaluated = closing.clone();
    evaluated.prep = WlfmPrep::Evaluated;
    evaluated.sizes = vec![n];
    let e = check_wrap_shape(&evaluated, BOUND).expect_err("the polynomial arm refuses");
    assert!(
        e.contains(&format!("1 groups of {full_polys} polynomials")),
        "{e}"
    );
}

/// Review LOW-5: the closing fork's tag, the V2 layout's (the closing stack is the prefix's only
/// commitment), as a literal. It is not an input of the level's identity, so the pinned identity
/// above does not catch a revert to V1; this does.
#[test]
fn f4_the_closing_fork_tag_is_v2() {
    use super::wlfm::{CLOSING_PREFIXES_TAG, closing_head};
    assert_eq!(CLOSING_PREFIXES_TAG, b"LAMBDAVM_LFM_CLOSING_PREFIX_V2/B");
    assert_eq!(CLOSING_PREFIXES_TAG.len(), 32);
    let head = closing_head(3);
    assert_eq!(&head[..32], CLOSING_PREFIXES_TAG);
    assert_eq!(&head[32..], &3u64.to_le_bytes());
}

/// F4 T7 / mutant M3 on REAL shapes (box CPU; `CENSUS_ELF`, `F4_FIXED_FILE` a fixed-chain file of
/// 25475471, whose level 1 cuts 4 groups on the full widths and 3 on the stacked ones): the fixed
/// chain's level-1 artifacts are cut on the stacked shapes, the two cuts differ, and the old cut
/// (full widths) against the new key is refused: the verifier frame refuses those artifacts by
/// name, and their identity is not the key's. Under M3 (the old cut in `wlfm_shape`) the build's
/// cut is the full one and this test turns red.
#[cfg(not(feature = "blake2b-320"))] // the 128 suite's file and cut (`wlfm::CLOSING_CUT_FULL`)
#[test]
#[ignore = "needs CENSUS_ELF and F4_FIXED_FILE; box CPU"]
fn f4_level1_on_real_shapes_cuts_on_stacked_widths_and_refuses_the_old_cut() {
    use super::last_level::ProofCompression;
    use super::wlfm::{check_verifier_frame, wlfm_group_polys, wlfm_program_id};
    use stark::multilinear_block::block_groups;
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
    let c = ProofCompression::Four;
    let bytes = std::fs::read(env("F4_FIXED_FILE")).expect("fixed file");
    let (_, file) = super::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(c))
        .expect("a version-6 file");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let a = super::levels::fixed_level1_artifacts(&elf, &format, file.statement.view(), c)
        .expect("level 1's artifacts");
    assert_eq!(a.prep, WlfmPrep::Closing);
    let airs = a.airs();
    let full = a.shapes(&airs);
    let stacked = a.stacked_shapes(&airs).expect("stacked shapes");
    let cap = a.config.format.stack;
    let full_cut = block_groups(&full, cap, wlfm_group_polys()).expect("the full cut");
    let stacked_cut = block_groups(&stacked, cap, wlfm_group_polys()).expect("the stacked cut");
    println!(
        "F4 L1 CUT: stacked {} groups {stacked_cut:?} | full {} groups {full_cut:?} | sizes {:?}",
        stacked_cut.len(),
        full_cut.len(),
        a.sizes
    );
    assert_ne!(full_cut, stacked_cut, "this statement's two cuts differ");
    assert_eq!(a.sizes, stacked_cut, "level 1 is cut on the stacked shapes");
    check_verifier_frame(&a).expect("the key's own artifacts pass the frame");
    let mut old = a.clone();
    old.sizes = full_cut;
    let e = check_verifier_frame(&old).expect_err("the old cut against the new key");
    assert!(
        e.contains("the artifacts' groups are not their shapes'"),
        "{e}"
    );
    assert_ne!(
        wlfm_program_id(&old),
        a.program_id,
        "the old cut's identity is not the key's"
    );
}

/// Design W's join composition of catalog legs (each wrap's leg arena then its entry arena, the
/// entry's id cells published after the legs, then the one catalog root both legs walked to, as
/// `cluster_levels::w_join_program` lays them out) on the closing fixture: the honest entries
/// accept and the published words are the entries' ids and the catalog's root (the word the
/// verifier supplies from the pinned list); a wrong closing root, a changed id, and another member
/// with its own valid path (for leg 0 and for leg 1) are refused; leg 1 alone walked to another
/// catalog holding the honest entry is refused (the legs' root equality); legs both walked to
/// another catalog that holds the honest entry publish that catalog's root, which is not the list's.
#[test]
#[cfg(not(feature = "blake2b-320"))]
fn w_join_composition_publishes_entry_ids_and_refuses_wrong_entries() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::route2_catalog::{Catalog, Entry, leaf_of};
    use super::wlfm_leg::{LegCatalog, emit_wlfm_leg_catalog, leg_catalog_arena, leg_entry_of};
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let build = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::with_prep(WlfmPrep::Closing),
        true,
    )
    .expect("the lean fixture builds");
    let a = &build.artifacts;
    let proof = prove_wlfm(&program, &build, &[]).expect("proves");
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    const TAG: u64 = 0x5717;
    let mine = leg_entry_of(a);
    let fake = |i: usize| Entry {
        id: core::array::from_fn(|j| (i * 37 + j) as u8),
        roots: (0..mine.roots.len())
            .map(|r| core::array::from_fn(|j| (i * 11 + r * 5 + j) as u8 ^ 0xA5))
            .collect(),
    };
    // Five list entries: the honest wrap under two leaf tiers (indices 1 and 3), fakes elsewhere.
    let mut entries: Vec<Entry> = (0..5).map(fake).collect();
    entries[1] = mine.clone();
    entries[3] = mine.clone();
    let catalog_of = |entries: &[Entry]| {
        Catalog::build(&entries.iter().map(|e| leaf_of(TAG, e)).collect::<Vec<_>>())
    };
    let cat = catalog_of(&entries);
    // The join's catalog states no root: the legs' walked root is a published word.
    let lc = LegCatalog {
        class_tag: TAG,
        r1: None,
        depth: cat.depth(),
    };
    let mut b = super::wlfm_leg::wlfm_leg_builder();
    let mut ids = Vec::new();
    let mut roots = Vec::new();
    for k in 0..2 {
        let arena = b.declare_arena(0);
        assert_eq!(arena as usize, 2 * k, "leg k's arena");
        let (_leg, (id, root)) = emit_wlfm_leg_catalog(&mut b, &child, arena, &lc).expect("emits");
        ids.push(id);
        roots.push(root.expect("a walked root"));
    }
    let root = super::cluster_levels::w_bind_catalog_root(&mut b, &roots).expect("one root");
    for id in ids.iter().chain([&root]) {
        for &cell in id.cells() {
            b.public(cell);
        }
    }
    let join = super::whir_block::finish_program(b).expect("admits");
    assert_eq!(join.arena_schema.lens.len(), 4, "leg, entry, leg, entry");
    let arena = wlfm_leg_arena(&child, &proof).expect("the arena builds");
    let at = |e: &Entry, i: usize| leg_catalog_arena(e, i, &cat.path(i));
    let run = |e0: Vec<super::word::LfmWord>, e1: Vec<super::word::LfmWord>| {
        execute(&join, &[arena.clone(), e0, arena.clone(), e1])
    };
    let words = |r: &super::executor::LfmExecution| -> Vec<super::word::LfmWord> {
        r.public_words.iter().map(|(_, w)| *w).collect()
    };
    let wrap = super::edsl::WrapHash::Blake3;
    let honest = run(at(&mine, 1), at(&mine, 3)).expect("the honest entries accept");
    let want = super::proof_arena::commitment_words_for(&mine.id, wrap);
    let want_root = super::proof_arena::commitment_words_for(&cat.root(), wrap);
    let got = words(&honest);
    let n = want.len();
    assert_eq!(
        got.len(),
        2 * n + want_root.len(),
        "two ids and the root published"
    );
    assert_eq!(&got[..n], &want[..], "leg 0 publishes its entry's id");
    assert_eq!(&got[n..2 * n], &want[..], "leg 1 publishes its entry's id");
    assert_eq!(
        &got[2 * n..],
        &want_root[..],
        "the catalog's root is published"
    );
    eprintln!(
        "W join composition: {} instructions, depth {}, published {} words",
        join.instrs.len(),
        cat.depth(),
        got.len()
    );
    // A wrong closing root (no member): its walk reaches another root than leg 0's.
    let mut alt_root = mine.clone();
    alt_root.roots[0][0] ^= 1;
    assert!(
        run(at(&mine, 1), leg_catalog_arena(&alt_root, 3, &cat.path(3))).is_err(),
        "a wrong root accepted"
    );
    // A changed id (no member): refused.
    let mut alt_id = mine.clone();
    alt_id.id[0] ^= 1;
    assert!(
        run(leg_catalog_arena(&alt_id, 1, &cat.path(1)), at(&mine, 3)).is_err(),
        "a changed id accepted"
    );
    // Another member with its own valid path in place of the honest wrap: refused (the wrap's
    // proof does not verify under that member's id and roots).
    assert!(
        run(at(&entries[0], 0), at(&mine, 3)).is_err(),
        "another member for leg 0 accepted"
    );
    assert!(
        run(at(&mine, 1), at(&entries[4], 4)).is_err(),
        "another member for leg 1 accepted"
    );
    // Leg 0 on the list's catalog, leg 1 on another catalog of the same depth that also holds the
    // honest entry: only the legs' root equality (`w_bind_catalog_root`) ties leg 1 to the catalog
    // the verifier supplies (the published root is leg 0's), and it refuses.
    let mut theirs: Vec<Entry> = (10..15).map(fake).collect();
    theirs[2] = mine.clone();
    let cat_b = catalog_of(&theirs);
    assert_eq!(
        cat.depth(),
        cat_b.depth(),
        "the same depth: one join program"
    );
    assert_ne!(cat.root(), cat_b.root());
    assert!(
        run(at(&mine, 1), leg_catalog_arena(&mine, 2, &cat_b.path(2))).is_err(),
        "leg 1 on another catalog accepted"
    );
    // Both legs walked to another catalog holding the honest entry: the execution publishes that
    // catalog's root, which the verifier's word (the pinned list's root) refuses.
    let mut other = entries.clone();
    other[0] = fake(9);
    let cat2 = catalog_of(&other);
    let at2 = |e: &Entry, i: usize| leg_catalog_arena(e, i, &cat2.path(i));
    let moved = run(at2(&mine, 1), at2(&mine, 3)).expect("another catalog walks");
    assert_ne!(
        &words(&moved)[2 * n..],
        &want_root[..],
        "another catalog published the list's root"
    );
}

/// Design W: a W list entry is used only when its wrap identity is the one its stated shape and
/// closing roots give under the verifier's own levers for the wrap (level 2 of a three-level stop).
/// The closing fixture's wrap built as the release builds one: its entry accepted; a changed
/// closing root, a changed identity and a changed shape refused. (The fixture builds at
/// its natural tables, outside the levels' canonical tier choice.)
#[test]
#[cfg(not(feature = "blake2b-320"))]
fn a_w_list_entry_is_held_to_its_shape_and_roots() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::cluster_levels::WList;
    use super::last_level::ProofCompression;
    use super::levels::{ChainKind, LevelStop, build_level_admitting, next_program};
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let build = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::with_prep(WlfmPrep::Closing),
        true,
    )
    .expect("the lean fixture builds");
    let proof = prove_wlfm(&program, &build, &[]).expect("proves");
    let child = WlfmChild {
        artifacts: build.artifacts.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    let (wrap, _) = next_program(&child, 2, false).expect("the wrap's program");
    let level = build_level_admitting(
        wrap,
        None,
        (LevelStop::Levels(3), 2),
        ProofCompression::Four.last(),
        ChainKind::TierClosing,
    )
    .expect("the wrap builds");
    let a = level.build.artifacts.without_columns();
    let honest = WList::entry_of_wrap(super::designb_tier::level1_tier(&build.artifacts), &a);
    WList::check_entry(&honest).expect("the honest entry is accepted");
    let mut root = honest.clone();
    root.last_roots[0][0] ^= 1;
    assert!(
        WList::check_entry(&root).is_err(),
        "a changed closing root accepted"
    );
    let mut id = honest.clone();
    id.upper_ids[0][0] ^= 1;
    assert!(
        WList::check_entry(&id).is_err(),
        "a changed identity accepted"
    );
    let mut shape = honest.clone();
    shape.last.lfm_chunks[0][0] += 1;
    assert!(
        WList::check_entry(&shape).is_err(),
        "a changed shape accepted"
    );
}

/// ★ A tier chain's last level on the real paths. The PROVER's: built by the levels' own builder,
/// which settles the identity as it commits, then proved. The VERIFIER's: rebuilt from a release
/// entry that states the level's shape, its closing roots and its identity. The two identities and
/// the two configs are equal, and the prover's proof, its nodes in one list, is accepted under the
/// verifier's artifacts. (A path form folded into the identity on one side alone is refused here.)
/// At its natural tables, as the fixture above.
#[test]
#[cfg(not(feature = "blake2b-320"))]
fn a_tier_chains_last_level_proves_under_the_artifacts_its_verifier_rebuilds() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::designb_tier::{TierEntry, level1_tier};
    use super::last_level::ProofCompression;
    use super::levels::{ChainKind, LevelStop, build_level_admitting, tier_last_artifacts};
    use super::route2_key::LastShape;
    use multilinear::whir_chain::PathForm;
    // Two queries on the level below alone: a last level's counts are its round form's own.
    let fast = test_format::set(Some(2));
    let last = ProofCompression::Two.last();
    let program = super::b3l_wlfm_tests::honest();
    let below = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::with_prep(WlfmPrep::Closing),
        true,
    )
    .expect("the lean fixture builds");
    let proof = prove_wlfm(&program, &below, &[]).expect("proves");
    let child = WlfmChild {
        artifacts: below.artifacts.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits");
    let arena = wlfm_leg_arena(&child, &proof).expect("the leg's arena");
    drop(fast);
    let top = build_level_admitting(
        leg,
        Some(3),
        (LevelStop::Levels(2), 2),
        last,
        ChainKind::TierClosing,
    )
    .expect("the prover's last level");
    let prover = &top.build.artifacts;
    assert_eq!(prover.prep, WlfmPrep::ClosingHost);
    let entry = TierEntry {
        l1: level1_tier(&below.artifacts),
        levels: 2,
        upper_ids: vec![prover.program_id],
        last: LastShape::of(prover),
        last_roots: prover.stacks[0].roots.clone(),
    };
    let verifier = tier_last_artifacts(&entry, last).expect("the verifier's last level");
    assert_eq!(verifier.program_id, prover.program_id, "one identity");
    assert_eq!(verifier.config, prover.config, "one config");
    assert_eq!(verifier.config.format.paths, PathForm::Frontier);
    let proof = prove_wlfm(&top.program, &top.build, &[arena]).expect("the last level proves");
    let nodes = proof.proof.columns[0].polys[0]
        .frontier()
        .expect("one list");
    assert!(!nodes.is_empty());
    verify_wlfm(&verifier, &proof, &proof.public_words).expect("accepted by the verifier's own");
    // The form is the verifier's: under paths the same proof is refused.
    let mut capped = verifier;
    capped.config.format.paths = PathForm::Capped;
    verify_wlfm(&capped, &proof, &proof.public_words).expect_err("no paths in it");
}

/// ★ A rebuild holds an entry's last level as the level known to be the last, whatever the wrap's
/// stop says of its tables: an entry that is recut already states padded tables, which may not fit
/// the wrap any more ([`super::designb_tier`]'s test has a released one), and the chain took its
/// stop decision before the recut. Here a wrap of no polynomial stands for that stop: nothing fits
/// it. The entry is taken; with another closing root or identity it is refused.
/// The level below is built at its natural tables, outside the levels' canonical tier choice, so the
/// test runs in the tier-key builds, whose release tool this is, as in the plain one.
#[test]
#[cfg(not(feature = "blake2b-320"))]
fn a_rebuild_holds_a_last_level_the_wraps_stop_would_not_take() {
    use super::designb_tier::{OldEntry, TierEntry, level1_tier};
    use super::last_level::ProofCompression;
    use super::levels::{ChainKind, LevelStop, build_level_admitting, holds_old_last};
    use super::route2_key::LastShape;
    use super::wlfm::canon_tiers::{Mode, trial};
    let fast = test_format::set(Some(2));
    let last = ProofCompression::Two.last();
    let below = trial(Mode::Natural, || {
        build_wlfm_under(
            &super::b3l_wlfm_tests::honest(),
            super::hash::HasherKind::Poseidon1W16,
            WlfmRate::Two,
            WlfmLevers::with_prep(WlfmPrep::Closing),
            true,
        )
    })
    .expect("the lean fixture builds");
    let child = WlfmChild {
        artifacts: below.artifacts.without_columns(),
        num_public_words: 0,
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits");
    drop(fast);
    let (kind, at) = (ChainKind::TierClosing, |stop| (stop, 2));
    let top = build_level_admitting(leg, Some(3), at(LevelStop::Levels(2)), last, kind)
        .expect("the last level");
    let a = &top.build.artifacts;
    assert_eq!(a.prep, WlfmPrep::ClosingHost);
    let honest = TierEntry {
        l1: level1_tier(&below.artifacts),
        levels: 2,
        upper_ids: vec![a.program_id],
        last: LastShape::of(a),
        last_roots: a.stacks[0].roots.clone(),
    };
    let none_fits = at(LevelStop::Wrap { polys: 0 });
    let hold = |entry: &TierEntry| {
        holds_old_last(
            &top.program,
            Some(3),
            none_fits,
            kind,
            OldEntry { entry, last },
        )
    };
    hold(&honest).expect("the entry's own last level");
    for tamper in [(|e| e.last_roots[0][0] ^= 1) as fn(&mut TierEntry), |e| {
        e.upper_ids[0][0] ^= 1
    }] {
        let mut wrong = honest.clone();
        tamper(&mut wrong);
        let why = hold(&wrong).expect_err("another root or identity");
        assert!(why.contains("another root or identity"), "{why}");
    }
}

/// ★ A body of several chains is refused by name. The frontier form sends no count, so one chain
/// alone can own a body's nodes. A level of several chains, which only the two-level profile gives,
/// is refused when the prover prepares it as a last level, and by the writer and the reader, each
/// by itself; the refusal names the compression. Under paths the same level is taken.
#[test]
#[cfg(not(feature = "blake2b-320"))]
fn a_frontier_body_of_several_chains_is_refused_by_name() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::last_level::LastLevel;
    use super::levels::check_frontier_chains;
    use super::wire::{TightShape, decode_tight, encode_tight};
    use super::wlfm::{StackPlace, prepare_wlfm_rounds};
    // Small stacks and one stacked polynomial a group: several groups, a chain each.
    let _stack = test_format::set_stack_log(17);
    let _groups = test_format::set_group_polys(1);
    let program = super::b3l_wlfm_tests::honest();
    let levers = WlfmLevers {
        prep: WlfmPrep::EvaluatedBound,
        ..LastLevel::ON.levers()
    };
    let hasher = super::level_split_tests::HASHER;
    let mut pre = prepare_wlfm_rounds(&program, hasher, WlfmRate::Two, levers, Some(3))
        .expect("a last level bound by its statement");
    pre.bind([7; multilinear::whir_hash::WHIR_DIGEST_BYTES])
        .expect("bound");
    let build = pre.commit(StackPlace::Host).expect("builds");
    let a = &build.artifacts;
    let proof = prove_wlfm(&program, &build, &[]).expect("proves");
    let chains: usize = proof.proof.columns.iter().map(|g| g.polys.len()).sum();
    assert!(chains > 1, "{chains} chain");
    let words: Vec<_> = proof.public_words.iter().map(|(_, word)| *word).collect();
    let shape = TightShape::of(a).expect("taken under paths");
    let body = encode_tight(&proof, &shape, &words, 0..0).expect("written under paths");
    decode_tight(&body, &shape, words.clone(), 0..0).expect("read under paths");
    let named = |who: &str, verdict: Result<(), String>| {
        let why = verdict.expect_err(who);
        assert!(why.contains(&format!("{chains} chains")), "{who}: {why}");
        assert!(why.contains("compression 1"), "{who}: {why}");
    };
    let frontier = a.clone().with_frontier().expect("host-verified");
    named("the prover's last level", check_frontier_chains(&frontier));
    named(
        "the shape both sides derive",
        TightShape::of(&frontier).map(drop),
    );
    let shape = shape.under_frontiers();
    let written = encode_tight(&proof, &shape, &words, 0..0);
    named("the writer", written.map(drop));
    let read = decode_tight(&body, &shape, words, 0..0);
    named("the reader", read.map(drop));
}
