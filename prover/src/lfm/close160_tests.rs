//! Route 2's fixed closing chain through the production level maker
//! ([`super::levels::next_program`]), in every build: under `blake2b-320` the leg programs hash
//! with the B2L instruction, so levels 2 and 3 carry `B2L_ROUND` / `B2L_HEAD` tables, the closing
//! stack commits their instruction columns, and every identity and root is 40 bytes wide.
//!
//! What a key build or load derives (each level's artifacts from the child's shape alone, no
//! proof) must be what the prover proved: the prover's proof of each level verifies against the
//! key-side artifacts, and their table names, heights, roots and ids agree. A closing point or
//! value changed, the closing opening left out, or a closing root's last byte changed is refused.

use super::levels::{ChainKind, DEFAULT_BLOCK_LAST, chain_lean_tail, levers_bound, next_program};
use super::wlfm::{
    ClosingTamper, WlfmArtifacts, WlfmBuild, WlfmPrep, WlfmProof, WlfmRate, build_wlfm_under,
    poc_closing_probe, prepare_wlfm_rounds, prove_wlfm, test_format, verify_wlfm, wlfm_program_id,
};
use super::wlfm_leg::{WlfmChild, wlfm_leg_arena, wlfm_leg_closing};
use crate::tables::types::FE;

const HASHER: super::hash::HasherKind = super::hash::HasherKind::Poseidon1W16;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn names(a: &WlfmArtifacts) -> Vec<String> {
    let airs = a.airs();
    airs.air_refs()
        .iter()
        .map(|air| air.name().to_string())
        .collect()
}

fn roots(a: &WlfmArtifacts) -> Vec<multilinear::whir_commit::Commitment> {
    a.stacks
        .iter()
        .flat_map(|s| s.roots.iter().copied())
        .collect()
}

fn child_of(build: &WlfmBuild, proof: &WlfmProof) -> WlfmChild {
    WlfmChild {
        artifacts: build.artifacts.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    }
}

/// The key side of level `index` above `child`: the program from the production level maker and
/// the artifacts prepared and committed on the host, as `levels::fixed_chain` derives them.
fn key_level(child: &WlfmChild, index: usize, is_last: bool) -> WlfmArtifacts {
    let (program, _) = next_program(child, index, false).expect("the level program emits");
    let levers = levers_bound(
        DEFAULT_BLOCK_LAST,
        ChainKind::after(&child.artifacts),
        index,
        is_last,
    );
    prepare_wlfm_rounds(&program, HASHER, WlfmRate::Two, levers, None)
        .expect("the key side prepares")
        .commit(super::wlfm::StackPlace::Host)
        .expect("the key side commits")
        .artifacts
}

fn print_level(index: usize, a: &WlfmArtifacts, proof: Option<&WlfmProof>) {
    let n = names(a);
    let b2l = n.iter().filter(|s| s.starts_with("B2L")).count();
    let b3l = n.iter().filter(|s| s.starts_with("B3L")).count();
    println!(
        "CLOSE160 level {index}: {:?} · {} tables ({b2l} B2L, {b3l} B3L) · groups {:?} · \
         stacks {} · roots {} · id {} · words {:?}",
        a.prep,
        a.table_num_vars.len(),
        a.sizes,
        a.stacks.len(),
        roots(a).len(),
        hex(&a.program_id),
        proof.map(|p| p.public_words.len()),
    );
    println!(
        "CLOSE160 level {index} lean shape: b3 rounds {:?} heads {:?} · b2l rounds {:?} heads {:?} \
         · mux {:?} cap {:?} cap_read {:?}",
        a.b3l.rounds,
        a.b3l.heads,
        a.b3l.b2l_rounds(),
        a.b3l.b2l_heads(),
        a.b3l.muxes,
        a.b3l.caps,
        a.b3l.cap_reads,
    );
    let tables: Vec<String> = n
        .iter()
        .zip(&a.table_num_vars)
        .map(|(name, v)| format!("{name}:{v}"))
        .collect();
    println!("CLOSE160 level {index} tables {}", tables.join(" "));
}

/// The prover side and the key side of one level agree: names, heights, groups, stacks, roots
/// and the identity.
fn assert_same_level(index: usize, prover: &WlfmArtifacts, key: &WlfmArtifacts) {
    assert_eq!(names(prover), names(key), "level {index}: table names");
    assert_eq!(
        prover.table_num_vars, key.table_num_vars,
        "level {index}: table heights"
    );
    assert_eq!(prover.sizes, key.sizes, "level {index}: groups");
    assert_eq!(prover.b3l, key.b3l, "level {index}: lean shape");
    assert_eq!(roots(prover), roots(key), "level {index}: roots");
    assert_eq!(prover.program_id, key.program_id, "level {index}: identity");
}

/// ★ Pieces 5 and 5b (box CPU): the fixed chain Closing -> Closing -> Evaluated, each level above
/// level 1 made by `next_program` (the chain's lean tail: 2^16 from level 3 on) and built under
/// the fixed chain's levers, proved and verified natively. Each proof verifies against the key
/// side's artifacts, which agree with the prover's by name, height, root and id. Under
/// `blake2b-320`: levels 2 and 3 hold B2L tables; every id and root has a nonzero 40-byte tail;
/// level 3's lean shape is its B3L and B2L rows cut at 2^16. Refused: level 2's closing value or
/// point changed (four tampers), level 2's closing opening left out, a level-2 closing word
/// changed in level 3's arena, level 3's leg over a level-2 key whose closing root's LAST byte
/// changed, and one changed level-1 word under the last level.
#[test]
#[ignore = "proves two leg levels; box CPU"]
fn close160_fixed_chain_through_next_program_agrees_with_the_key_and_refuses_tampers() {
    let _fast = test_format::set(Some(2));
    let last = DEFAULT_BLOCK_LAST;
    let program = super::b3l_wlfm_tests::honest();
    let l1 = build_wlfm_under(
        &program,
        HASHER,
        WlfmRate::Two,
        levers_bound(last, ChainKind::FixedClosing, 1, false),
        true,
    )
    .expect("level 1 builds");
    let p1 = prove_wlfm(&program, &l1, &[]).expect("level 1 proves");
    verify_wlfm(&l1.artifacts, &p1, &p1.public_words).expect("level 1 verifies");
    print_level(1, &l1.artifacts, Some(&p1));
    let mut builds = vec![l1];
    let mut proofs = vec![p1];
    let mut arenas = vec![Vec::new()];
    for index in 2..=3usize {
        let is_last = index == 3;
        let child = child_of(&builds[index - 2], &proofs[index - 2]);
        let kind = ChainKind::after(&child.artifacts);
        assert_eq!(
            kind,
            ChainKind::FixedClosing,
            "level {index}: above a closing level"
        );
        let (leg, _) = next_program(&child, index, false).expect("the level program emits");
        assert_eq!(
            leg.lean_tail,
            chain_lean_tail(kind, index),
            "level {index}: the chain's lean tail"
        );
        if index >= 3 {
            assert_eq!(
                leg.lean_tail,
                Some(super::b3l_tables::ROUTE2_FIXED_UPPER_TAIL_LOG),
                "level {index}: the fixed chain's tail 2^16"
            );
        }
        let arena = wlfm_leg_arena(&child, &proofs[index - 2]).expect("the arena builds");
        // The prover's stacks on the card in a cuda build (the key side's on the host).
        let build = build_wlfm_under(
            &leg,
            HASHER,
            WlfmRate::Two,
            levers_bound(last, kind, index, is_last),
            !cfg!(feature = "cuda"),
        )
        .unwrap_or_else(|e| panic!("level {index} builds: {e}"));
        let want = if is_last {
            WlfmPrep::Evaluated
        } else {
            WlfmPrep::Closing
        };
        assert_eq!(build.artifacts.prep, want, "level {index}'s binding");
        let proof = prove_wlfm(&leg, &build, std::slice::from_ref(&arena))
            .unwrap_or_else(|e| panic!("level {index} proves: {e}"));
        verify_wlfm(&build.artifacts, &proof, &proof.public_words)
            .unwrap_or_else(|e| panic!("level {index} verifies: {e}"));
        print_level(index, &build.artifacts, Some(&proof));
        // The key side, from the child's shape alone.
        let key = key_level(&child, index, is_last);
        assert_same_level(index, &build.artifacts, &key);
        verify_wlfm(&key, &proof, &proof.public_words)
            .unwrap_or_else(|e| panic!("level {index}'s proof against the key side: {e}"));
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        {
            let b = &build.artifacts.b3l;
            assert!(
                !b.b2l_heads().is_empty(),
                "level {index}: the leg hashes with the B2L instruction"
            );
            if is_last {
                let g = &leg.groups;
                assert_eq!(
                    *b,
                    super::b3l_tables::B3lShape::of_rows_with_tail(
                        g.b3l.real_rows,
                        g.b2l.real_rows,
                        g.mux.real_rows,
                        g.cap.real_rows,
                        g.cap_read.real_rows,
                        false,
                        Some(super::b3l_tables::ROUTE2_FIXED_UPPER_TAIL_LOG),
                    ),
                    "level 3: the B3L and B2L rows cut at 2^16"
                );
            }
        }
        builds.push(build);
        proofs.push(proof);
        arenas.push(arena);
    }
    #[cfg(feature = "blake2b-320")]
    for (k, b) in builds.iter().enumerate() {
        let a = &b.artifacts;
        assert_ne!(
            a.program_id[32..],
            [0u8; 8],
            "level {}: the id's tail",
            k + 1
        );
        for r in roots(a) {
            assert_ne!(r[32..], [0u8; 8], "level {}: a root's tail", k + 1);
        }
    }

    // Level 2 (a closing level over B2L tables): its closing claims tampered, natively.
    let (a2, p2) = (&builds[1].artifacts, &proofs[1]);
    assert_eq!(a2.prep, WlfmPrep::Closing);
    poc_closing_probe(a2, p2, ClosingTamper::None).expect("the honest probe accepts");
    for tamper in [
        ClosingTamper::BeforeAbsorb,
        ClosingTamper::AfterAbsorb,
        ClosingTamper::PointBeforeAbsorb,
        ClosingTamper::PointInAbsorbOnly,
    ] {
        let r = poc_closing_probe(a2, p2, tamper);
        println!("CLOSE160 level 2 {tamper:?}: {r:?}");
        assert!(r.is_err(), "level 2: {tamper:?} accepted");
    }
    let mut omitted = p2.clone();
    omitted.prepared.clear();
    let r = verify_wlfm(a2, &omitted, &omitted.public_words);
    println!("CLOSE160 level 2 without its closing opening: {r:?}");
    assert!(r.is_err(), "level 2 verified without its closing opening");

    // In-guest (level 3's leg over level 2): one closing word changed is refused.
    let child2 = child_of(&builds[1], p2);
    let (leg3, _) = next_program(&child2, 3, false).expect("level 3 emits");
    let arena3 = arenas[2].clone();
    super::executor::execute(&leg3, std::slice::from_ref(&arena3))
        .expect("the leg accepts the honest proof");
    let closing = wlfm_leg_closing(&child2, &p2.prepared[0]).expect("closing words");
    let at = arena3.len() - closing.len() + closing.len() / 2;
    let mut bad = arena3.clone();
    bad[at][0] += FE::one();
    assert!(
        super::executor::execute(&leg3, &[bad]).is_err(),
        "level 3's leg accepted a changed closing word"
    );
    // The key's closing root with its LAST byte changed: the identity moves, and level 3's leg
    // emitted over that key refuses the honest proof (the root's every byte is a constant of the
    // leg).
    let mut forged = child2.artifacts.clone();
    let last_byte = forged.stacks[0].roots[0].len() - 1;
    forged.stacks[0].roots[0][last_byte] ^= 1;
    assert_ne!(
        wlfm_program_id(&forged),
        wlfm_program_id(&child2.artifacts),
        "a closing root's last byte moves the identity"
    );
    let forged_child = WlfmChild {
        artifacts: forged,
        ..child2.clone()
    };
    // Named: the failed assert (an `assert_eq` lowers to its difference divided by the constant
    // zero, and LFM_BALU / LFM_XALU's `sel·(b·out − a)` with b = 0 forces the difference to zero,
    // a constraint, not a witness rule) lies in the closing opening's part of the leg, at its
    // round-0 cap authentication against the key's root (`whir_chain::emit_chain`, `tree_auth`).
    use super::whir_chain::onechain_steps::{Step, failed_at, failed_index, record};
    let (forged_leg, marks) = record(|| next_program(&forged_child, 3, false));
    let (forged_leg, _) = forged_leg.expect("the forged leg emits");
    let e = super::executor::execute(&forged_leg, std::slice::from_ref(&arena3))
        .map(|_| ())
        .expect_err("a closing root's last byte is not bound in-guest");
    let at = failed_index(&forged_leg, &e).expect("a failed assert");
    let closing_from = marks
        .iter()
        .find(|(s, _)| *s == Step::Closing)
        .map(|&(_, i)| i)
        .expect("the leg marks its closing piece");
    let step = failed_at(&forged_leg, &marks, &e);
    println!(
        "CLOSE160 level 3 leg over a closing root with its last byte changed: {e:?} · instruction \
         {at} (closing piece from {closing_from} of {}) · step {step:?}",
        forged_leg.instrs.len()
    );
    if let super::executor::LfmExecError::DivByZero { addr } = e {
        print!("{}", super::executor::locate_addr(&forged_leg, addr));
    }
    assert!(
        at >= closing_from,
        "the flipped root is refused in the closing opening, not before it"
    );
    assert_eq!(
        step,
        Some((Some(0), Step::RootCaps)),
        "the flipped root is refused where round 0's cap meets the root"
    );
    // The honest leg executes past that instruction: the refusal is the root's.
    let (honest_leg, _) = next_program(&child2, 3, false).expect("level 3 emits");
    assert_eq!(honest_leg.instrs.len(), forged_leg.instrs.len());
    super::executor::execute(&honest_leg, &[arena3]).expect("the honest leg accepts");

    // One level-1 word changed under the last level.
    let mut changed = proofs[2].public_words.clone();
    changed[0].1[0] += FE::one();
    assert!(
        verify_wlfm(&builds[2].artifacts, &proofs[2], &changed).is_err(),
        "the last level under one changed level-1 word"
    );
}

/// Pieces 5a (fast, no proof): the fixed chain's level-3 program over a closing child, from the
/// production level maker, takes tail 2^16 on BOTH lean families: its shape is its B3L and B2L
/// row counts cut at 2^16, and (under a BLAKE2b hash) the B2L rows are not dropped.
#[test]
fn close160_level3_shape_cuts_b3l_and_b2l_rows_at_tail_16() {
    use super::b3l_tables::{B3lShape, ROUTE2_FIXED_UPPER_TAIL_LOG};
    let _fast = test_format::set(Some(2));
    let fixture = super::b3l_wlfm_tests::honest();
    let closing = build_wlfm_under(
        &fixture,
        HASHER,
        WlfmRate::Two,
        levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false),
        true,
    )
    .expect("the lean fixture builds on a closing stack");
    let child = WlfmChild {
        artifacts: closing.artifacts.without_columns(),
        num_public_words: fixture.public_len as usize,
        cap_mux: None,
    };
    let (p3, _) = next_program(&child, 3, false).expect("level 3 emits");
    assert_eq!(p3.lean_tail, Some(ROUTE2_FIXED_UPPER_TAIL_LOG));
    let g = &p3.groups;
    let (b3, b2, m, k, r) = (
        g.b3l.real_rows,
        g.b2l.real_rows,
        g.mux.real_rows,
        g.cap.real_rows,
        g.cap_read.real_rows,
    );
    println!("CLOSE160 level-3 rows: b3 {b3} b2l {b2} mux {m} cap {k} cap_read {r}");
    let shape = B3lShape::of_program(&p3);
    assert_eq!(
        shape,
        B3lShape::of_rows_with_tail(b3, b2, m, k, r, false, Some(ROUTE2_FIXED_UPPER_TAIL_LOG))
    );
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        assert!(b2 > 0, "the leg hashes with the B2L instruction");
        assert!(
            !shape.b2l_heads().is_empty(),
            "the B2L rows are in the shape"
        );
        assert!(
            shape.b2l_rounds().iter().sum::<usize>() >= super::blake2b_lean::ROUNDS * b2,
            "every B2L round row has a padded row"
        );
    }
}

/// Piece 6 (box CPU, shape only, no proof): the fixed chain over the lean fixture priced under
/// compression 5's last level (blowup 8, at most two polynomials, the 2^30 argue bin) at the
/// production query counts. For each level from 3 on, prepared as the last: its wrap fit, its tight
/// bound by component and the file bound against [`super::levels::FIXED_FILE_LINE`]. The fixture's
/// level 1 is tiny, so its upper levels are the floor of a real chain's (a real block's level 3 sits
/// over a larger level 2): a level that misses the line here misses it on a real block too.
#[test]
#[ignore = "prices four leg levels at production queries; box CPU"]
fn close160_c5_prices_the_fixed_chain_levels_on_the_fixture() {
    use super::last_level::ProofCompression;
    use super::levels::{FIXED_FILE_FRAME, FIXED_FILE_LINE, fits_wrap, fixed_depth3_body_bound};
    use super::levels_file::FIXED_STATEMENT_CAP;
    let c = ProofCompression::Five;
    let last = c.last();
    let polys = 2;
    let fixture = super::b3l_wlfm_tests::honest();
    let l1 = build_wlfm_under(
        &fixture,
        HASHER,
        WlfmRate::Two,
        levers_bound(last, ChainKind::FixedClosing, 1, false),
        true,
    )
    .expect("level 1 builds on a closing stack");
    let mut child = WlfmChild {
        artifacts: l1.artifacts.without_columns(),
        num_public_words: fixture.public_len as usize,
        cap_mux: None,
    };
    let mut first_fit = None;
    for index in 2..=5usize {
        let (program, _) = next_program(&child, index, false).expect("the level program emits");
        if index >= 3 {
            let t = std::time::Instant::now();
            let as_last = prepare_wlfm_rounds(
                &program,
                HASHER,
                last.rate,
                levers_bound(last, ChainKind::FixedClosing, index, true),
                Some(3),
            )
            .unwrap_or_else(|e| panic!("level {index} prepares as the last: {e}"))
            .artifacts()
            .clone();
            let fits = fits_wrap(&as_last, last.rate, polys).expect("the wrap fit");
            let bound = fixed_depth3_body_bound(&as_last).expect("the bound");
            let file = FIXED_FILE_FRAME + FIXED_STATEMENT_CAP + bound;
            println!(
                "CLOSE160 C5 level {index} as last: wrap fit {fits} · {} tables · groups {:?} · \
                 heights {:?} · file bound {file} B vs line {FIXED_FILE_LINE}: {} ({:.1} s)",
                as_last.table_num_vars.len(),
                as_last.sizes,
                as_last.table_num_vars,
                if file <= FIXED_FILE_LINE {
                    "UNDER"
                } else {
                    "OVER"
                },
                t.elapsed().as_secs_f64()
            );
            if fits && first_fit.is_none() {
                first_fit = Some((index, file));
            }
        }
        let build = build_wlfm_under(
            &program,
            HASHER,
            WlfmRate::Two,
            levers_bound(last, ChainKind::FixedClosing, index, false),
            true,
        )
        .unwrap_or_else(|e| panic!("level {index} builds on a closing stack: {e}"));
        println!(
            "CLOSE160 C5 level {index} closing: {} tables · groups {:?} · rows b2l {} mux {}",
            build.artifacts.table_num_vars.len(),
            build.artifacts.sizes,
            program.groups.b2l.real_rows,
            program.groups.mux.real_rows,
        );
        child = WlfmChild {
            artifacts: build.artifacts.without_columns(),
            num_public_words: program.public_len as usize,
            cap_mux: None,
        };
    }
    println!("CLOSE160 C5 first wrap fit (level, file bound): {first_fit:?}");
}

/// Piece 5a (fast, shape only): an all-BLAKE2b program's lean shape at tail 2^16, just below, at
/// and above each threshold: the tail (2^16 round rows), the round chunk cap (2^18 round rows) and
/// the head tail (2^16 heads). Twelve round rows a compression. A B2-only program is not empty and
/// carries the B2L spread; no B3L family appears.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn close160_a_b2_only_shape_at_each_threshold() {
    use super::b3l_tables::{B3lShape, ROUTE2_FIXED_UPPER_TAIL_LOG};
    let tail = Some(ROUTE2_FIXED_UPPER_TAIL_LOG);
    let shape = |c: usize| B3lShape::of_rows_with_tail(0, c, 0, 0, 0, false, tail);
    assert_eq!(super::blake2b_lean::ROUNDS, 12);
    let k = 1usize << 10;
    for (c, rounds, heads) in [
        // 65,532 round rows: under the tail, one chunk.
        (5461usize, vec![64 * k], vec![8 * k]),
        // 65,544: one 2^16 chunk and the 8-row rest.
        (5462, vec![64 * k, 8], vec![8 * k]),
        // 262,140: under the 2^18 cap: 2^17, 2^16, then the tail's 2^16.
        (21_845, vec![128 * k, 64 * k, 64 * k], vec![32 * k]),
        // 262,152: one capped 2^18 chunk and the rest.
        (21_846, vec![256 * k, 8], vec![32 * k]),
        // Heads at the head tail: 65,535 heads, one chunk; 65,536, one; 65,537, a 2^16 and the rest.
        (
            65_535,
            vec![256 * k, 256 * k, 128 * k, 64 * k, 64 * k],
            vec![64 * k],
        ),
        (65_536, vec![256 * k, 256 * k, 256 * k], vec![64 * k]),
        (65_537, vec![256 * k, 256 * k, 256 * k, 16], vec![64 * k, 8]),
    ] {
        let s = shape(c);
        assert_eq!(
            s.b2l_rounds(),
            rounds.as_slice(),
            "{c} compressions: rounds"
        );
        assert_eq!(s.b2l_heads(), heads.as_slice(), "{c} compressions: heads");
        assert!(
            s.b2l_rounds().iter().sum::<usize>() >= 12 * c,
            "{c}: every round row has a padded row"
        );
        assert!(
            s.rounds.is_empty() && s.heads.is_empty(),
            "{c}: no B3L family"
        );
        assert!(
            !s.is_empty() && s.has_spread(),
            "{c}: a B2-only shape is a shape"
        );
    }
    assert!(shape(0).is_empty(), "no compression, no lean table");
}

/// Lane 121 (box CPU; `CENSUS_ELF`, `CENSUS_FILES` a colon list of fixed files): the fixed chain's
/// level-2 program census per file (rows by chip, front / groups / closing piece).
#[test]
#[ignore = "needs CENSUS_ELF and CENSUS_FILES; box CPU"]
fn close160_fixed_level2_census() {
    use super::last_level::ProofCompression;
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let c = ProofCompression::Five;
    for path in env("CENSUS_FILES").split(':') {
        let bytes = std::fs::read(path).expect("fixed file");
        let (_, file) = super::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(c))
            .expect("a fixed file");
        let lines = super::levels::fixed_level2_census(&elf, &format, file.statement.view(), c)
            .expect("the census");
        for l in lines {
            println!("L2CENSUS {path}: {l}");
        }
    }
}
