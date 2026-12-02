//! Level 1 bound by evaluation: a [`WlfmPrep::Digested`] level, its parent's
//! columns digest ([`super::wlfm_leg`]), the host's check
//! ([`super::wlfm::check_digested`]) and the default block's evaluation
//! binding ([`Level1Binding::Evaluated`]).
//!
//! - In small, on [`super::wlfm_tests`]'s program under BLAKE3: a digested
//!   level proves with no prepared stack and verifies on the host; its leg
//!   executes the proof's arena and publishes the child's words, then the
//!   digest the host computes from its own columns at the replayed points;
//!   each tamper of the check's input is refused by the reason that owns it,
//!   and so is one cell of any host column changed; a forged program of the
//!   same shape executes in the leg (nothing in-guest checks its columns) and
//!   only the host's check refuses it; each fault of the leg's digest (a
//!   column or a table left out, a wrong point, two columns swapped, values
//!   read from other cells than the walk checks) is refused by the host, and
//!   a leg detached from the walk's cells would let a forgery through; the
//!   prover's own columns refuse a forged proof's claims.
//! - The file's points as untrusted input.
//! - The default block under the evaluation binding is held by the default
//!   block's own suites ([`super::default_block_tests`]): its accept and
//!   tamper suite, and its mutants (level 1 under the prepared binding;
//!   level 1 with one assertion turned into a multiply: refused by the host's
//!   check, accepted with that check left out; level 2 forged the same way:
//!   refused by the last proof's check; the prover's leg leaving a column out
//!   of its digest: refused by the host's check, and by the last proof's
//!   check with the host's check left out).

use crate::tables::types::{FE, FEE};

use super::compiler::LfmProgram;
use super::executor::execute;
use super::levels::Level1Binding;
use super::wlfm::{
    DIGESTED_COLUMNS_TAG, DIGESTED_TABLE_HEAD, DigestedTable, StackPlace, WlfmBuild, WlfmFamily,
    WlfmLevers, WlfmPrep, WlfmProof, WlfmRate, check_claims_against_columns, check_digested,
    digest_words, digested_columns_digest, digested_columns_head, digested_table_head,
    evaluate_columns_at, prepare_wlfm, test_format, verify_wlfm, wlfm_reduced_claims,
};
use super::wlfm_leg::{
    DIGEST_PUBLIC_WORDS, WlfmChild, emit_wlfm_leg, faults, levels_leg_program,
    levels_leg_program_marked, wlfm_leg_arena, wlfm_leg_builder, wlfm_leg_program,
    wlfm_leg_program_marked, wlfm_leg_words,
};
use super::wlfm_tests::{HASHER, forged, honest, prove};
use super::word::{LfmWord, ext_word};

/// The statement a test's digested level is bound to.
const STATEMENT: [u8; 32] = [7u8; 32];

fn digested_levers() -> WlfmLevers {
    WlfmLevers {
        prep: WlfmPrep::Digested,
        ..WlfmLevers::with_family(WlfmFamily::B3)
    }
}

/// `program`'s digested build at `rate`, bound to `statement`, on the host.
fn digested(program: &LfmProgram, rate: WlfmRate, statement: [u8; 32]) -> WlfmBuild {
    let mut pre = prepare_wlfm(program, HASHER, rate, digested_levers())
        .unwrap_or_else(|e| panic!("the digested prebuild: {e}"));
    pre.bind(statement).expect("a digested prebuild binds");
    pre.commit(StackPlace::Host)
        .unwrap_or_else(|e| panic!("the digested build: {e}"))
}

fn child_of(build: &WlfmBuild, words: usize) -> WlfmChild {
    WlfmChild {
        artifacts: build.artifacts.without_columns(),
        num_public_words: words,
        cap_mux: None,
    }
}

fn runs(program: &LfmProgram, arena: Vec<LfmWord>) -> Result<Vec<(u32, LfmWord)>, String> {
    execute(program, &[arena], &HASHER)
        .map(|e| e.public_words)
        .map_err(|e| format!("{e:?}"))
}

/// The leg over `child` executed on `proof`'s arena: its published words.
fn leg_words(child: &WlfmChild, proof: &WlfmProof) -> Result<Vec<LfmWord>, String> {
    let leg = levels_leg_program(child)?;
    let arena = wlfm_leg_arena(child, proof)?;
    Ok(runs(&leg, arena)?.into_iter().map(|(_, w)| w).collect())
}

/// The levels' leg over `child` emitted under the digest fault `fault`,
/// executed on `proof`'s arena (and on `fresh` as its second arena, which
/// [`faults::DigestFault::FreshValues`] reads): its two digest words.
fn faulted_digest(
    child: &WlfmChild,
    proof: &WlfmProof,
    fault: faults::DigestFault,
    fresh: Option<Vec<LfmWord>>,
) -> Result<Vec<LfmWord>, String> {
    let leg = {
        let _fault = faults::set_digest(fault);
        levels_leg_program(child)?
    };
    let mut arenas = vec![wlfm_leg_arena(child, proof)?];
    arenas.extend(fresh);
    let words: Vec<LfmWord> = execute(&leg, &arenas, &HASHER)
        .map_err(|e| format!("{e:?}"))?
        .public_words
        .into_iter()
        .map(|(_, w)| w)
        .collect();
    Ok(words[proof.public_words.len()..].to_vec())
}

/// The replayed points of `proof` over `build`'s shape.
fn points_of(build: &WlfmBuild, proof: &WlfmProof) -> Vec<Vec<FEE>> {
    wlfm_reduced_claims(&build.artifacts.without_columns(), proof)
        .unwrap_or_else(|e| panic!("the replay: {e}"))
        .into_iter()
        .map(|(point, _)| point)
        .collect()
}

/// ⛔ The columns digest's heads are multiples of four bytes: its head (the
/// tag, the identity, the table count) and each table's (index, height,
/// count; the height four bytes), so every coordinate and value after them,
/// 24 bytes each, starts on a 4-byte boundary and the in-guest absorb splices
/// none of them (the leg refuses at emit time otherwise). Each field where
/// it is read.
#[test]
fn the_columns_digest_keeps_every_value_on_a_word_boundary() {
    let id = [9u8; 32];
    let head = digested_columns_head(&id, 5);
    assert_eq!(head.len(), DIGESTED_COLUMNS_TAG.len() + 32 + 8);
    assert!(head.len().is_multiple_of(4), "{} head bytes", head.len());
    assert_eq!(&head[..DIGESTED_COLUMNS_TAG.len()], DIGESTED_COLUMNS_TAG);
    assert_eq!(&head[DIGESTED_COLUMNS_TAG.len()..][..32], &id);
    assert_eq!(&head[head.len() - 8..], &5u64.to_le_bytes());
    let table = digested_table_head(0x0102_0304, 27, 0x0a0b);
    assert_eq!(DIGESTED_TABLE_HEAD, 20);
    assert!(DIGESTED_TABLE_HEAD.is_multiple_of(4));
    assert_eq!(&table[..8], &0x0102_0304u64.to_le_bytes());
    assert_eq!(
        &table[8..12],
        &27u32.to_le_bytes(),
        "the height, four bytes"
    );
    assert_eq!(&table[12..], &0x0a0bu64.to_le_bytes());
}

/// ⛔ The emitter's alignment refusal: a BLAKE3 transcript stands on a 4-byte
/// boundary after 0 and 4 constant bytes and off one after 3 (a felt
/// sponge's always stands on one); a leg whose digest takes one constant
/// byte more before its first table (a test's fault) is refused at emit time
/// as reaching a point off a 4-byte boundary, and the leg as built emits.
#[test]
fn a_digest_reaching_a_point_off_a_word_boundary_is_refused_at_emit_time() {
    use super::whir_transcript::WhirTranscript;
    let mut b = wlfm_leg_builder(WlfmFamily::B3);
    let mut t = WhirTranscript::for_builder(&mut b);
    assert!(t.on_word_boundary(), "an empty segment");
    t.absorb_const_bytes(&[1, 2, 3]);
    assert!(!t.on_word_boundary(), "3 bytes in");
    t.absorb_const_bytes(&[4]);
    assert!(t.on_word_boundary(), "4 bytes in");
    let mut p1 = wlfm_leg_builder(WlfmFamily::P1);
    let mut felts = WhirTranscript::for_builder(&mut p1);
    felts.absorb_const_bytes(&[1, 2, 3]);
    assert!(felts.on_word_boundary(), "a felt sponge");

    let _small = test_format::set(Some(12));
    let build = digested(&honest(), WlfmRate::Two, STATEMENT);
    let child = child_of(&build, 4);
    let e = {
        let _fault = faults::set_digest(faults::DigestFault::OddHead);
        levels_leg_program(&child)
    }
    .expect_err("a digest off a word boundary");
    assert!(e.contains("off a 4-byte boundary"), "{e}");
    levels_leg_program(&child).expect("the leg as built");
}

/// ⛔ The test switches are thread-local: set on one thread (a level
/// forged, the host's check left out, level 1's columns faulted, the leg's
/// digest faulted), another thread sees none of them; the prover's carry
/// installs the setting thread's on another and takes them away when its
/// guards drop; and the setting thread's own go when theirs drop.
#[test]
fn the_test_switches_reach_no_other_thread_unless_carried() {
    use super::levels::test_hooks::{self, Carried, Hooks};
    let unset = || {
        assert_eq!(test_hooks::get(), Hooks::default(), "hooks");
        assert_eq!(faults::get_digest(), faults::DigestFault::None, "digest");
    };
    unset();
    let carried = {
        let _forge = test_hooks::forge_level(2);
        let _skip = test_hooks::skip_digested_check();
        let _columns = test_hooks::fault_level1_columns();
        let _digest = faults::set_digest(faults::DigestFault::OmitColumn(1));
        let set = Hooks {
            forge_level: Some(2),
            skip_digested_check: true,
            fault_level1_columns: true,
            pieces: test_hooks::PiecesFault::None,
        };
        assert_eq!(test_hooks::get(), set);
        std::thread::scope(|scope| scope.spawn(unset).join()).expect("another thread");
        let carried = Carried::capture();
        std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    {
                        let _on = carried.install();
                        assert_eq!(test_hooks::get(), set, "carried hooks");
                        assert_eq!(
                            faults::get_digest(),
                            faults::DigestFault::OmitColumn(1),
                            "carried digest fault"
                        );
                    }
                    unset();
                })
                .join()
        })
        .expect("a carried thread");
        carried
    };
    unset();
    assert!(carried.forges(2) && carried.faults_the_digest() && carried.faults_level1_columns());
}

/// Every column evaluated at a point by one pass against a split equality
/// table is the column's multilinear extension there, at heights below,
/// at and above the split.
#[test]
fn every_column_is_evaluated_at_its_point_as_its_extension() {
    use multilinear::mle::Mle;
    for num_vars in [0usize, 1, 5, 12, 13, 15] {
        let columns: Vec<Mle<crate::tables::types::GoldilocksField>> = (0..3u64)
            .map(|c| {
                Mle::new(
                    (0..1u64 << num_vars)
                        .map(|i| FE::from(i.wrapping_mul(0x9E37_79B9) ^ (c << 40) ^ 5))
                        .collect(),
                )
                .expect("a column")
            })
            .collect();
        let point: Vec<FEE> = (0..num_vars as u64)
            .map(|k| FEE::new([FE::from(3 + k), FE::from(11 * k + 1), FE::from(k * k + 2)]))
            .collect();
        let fast = evaluate_columns_at(&columns, &point).expect("the columns evaluate");
        for (c, column) in columns.iter().enumerate() {
            assert_eq!(
                fast[c],
                column.evaluate_in_on_host(&point).expect("its extension"),
                "2^{num_vars} rows, column {c}"
            );
        }
        if num_vars > 0 {
            assert!(
                evaluate_columns_at(&columns, &point[1..]).is_err(),
                "a point of another height is refused"
            );
        }
    }
}

/// ★ A digested level: no prepared stack, no prepared opening, its identity
/// bound to its statement; the host verifies it with its own columns; its
/// leg executes the proof's arena and publishes the child's words, then the
/// two digest words, which are the host's digest of its columns at the
/// replayed points, and the prover's digest of the replayed claims too.
#[test]
fn a_digested_levels_leg_publishes_the_hosts_digest_of_its_columns() {
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    assert!(build.artifacts.stacks.is_empty(), "no prepared stack");
    assert_eq!(build.artifacts.bound, Some(STATEMENT));
    let proof = prove(&program, &build);
    assert!(proof.prepared.is_empty(), "no prepared opening");
    verify_wlfm(&build.artifacts, &proof, &proof.public_words)
        .unwrap_or_else(|e| panic!("the host verifies the digested level: {e}"));

    let child = child_of(&build, proof.public_words.len());
    assert_eq!(wlfm_leg_words(&child), proof.public_words.len() + 2);
    let words = leg_words(&child, &proof).unwrap_or_else(|e| panic!("the leg: {e}"));
    let top = proof.public_words.len();
    assert_eq!(words.len(), top + DIGEST_PUBLIC_WORDS);
    let child_words: Vec<LfmWord> = proof.public_words.iter().map(|(_, w)| *w).collect();
    assert_eq!(
        &words[..top],
        child_words.as_slice(),
        "the child's words first"
    );

    let claims = wlfm_reduced_claims(&build.artifacts.without_columns(), &proof)
        .unwrap_or_else(|e| panic!("the replay: {e}"));
    let tables = build.artifacts.digested_tables();
    assert_eq!(claims.len(), tables.len());
    assert!(!tables.is_empty(), "a program with instruction columns");
    let entries: Vec<DigestedTable<'_>> = tables
        .iter()
        .zip(&claims)
        .map(|(&(table, num_vars, _), (point, values))| DigestedTable {
            table,
            num_vars,
            point,
            values,
        })
        .collect();
    let prover = digested_columns_digest(WlfmFamily::B3, &build.artifacts.program_id, &entries)
        .expect("the digest");
    assert_eq!(
        digest_words(&prover).as_slice(),
        &words[top..],
        "the leg's digest is the claims' digest"
    );
    let points: Vec<Vec<FEE>> = claims.into_iter().map(|(point, _)| point).collect();
    check_digested(&build.artifacts, &points, &words[top..])
        .unwrap_or_else(|e| panic!("the host's check accepts the honest level: {e}"));
    println!(
        "DIGESTED LEVEL: {} tables with instruction columns · {} coordinates",
        points.len(),
        points.iter().map(Vec::len).sum::<usize>()
    );
}

/// ⛔ The host's check refuses each tamper of its input by its own reason:
/// one coordinate changed, a digest word changed (each: the digest differs),
/// a point left out or added (the count), a coordinate added (the height);
/// and artifacts bound to another statement (another identity, so another
/// digest). Two points of one height swapped:
/// [`two_tables_points_of_one_height_swapped_are_refused_by_the_digest`].
#[test]
fn the_digested_check_refuses_each_tamper_by_its_reason() {
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let proof = prove(&program, &build);
    let child = child_of(&build, proof.public_words.len());
    let words = leg_words(&child, &proof).expect("the leg");
    let top = proof.public_words.len();
    let digest = &words[top..];
    let points = points_of(&build, &proof);
    let refused = |points: &[Vec<FEE>], digest: &[LfmWord], why: &str, what: &str| {
        let e = check_digested(&build.artifacts, points, digest).expect_err(what);
        assert!(e.contains(why), "{what}: {e}");
    };
    let differs = "the published columns digest differs";

    let mut moved = points.clone();
    moved[0][0] += FEE::one();
    refused(&moved, digest, differs, "a changed coordinate");
    let mut word = digest.to_vec();
    word[1][2] += FE::one();
    refused(&points, &word, differs, "a changed digest word");
    refused(
        &points[1..],
        digest,
        "points for level 1's",
        "a point left out",
    );
    let mut more = points.clone();
    more.push(points[0].clone());
    refused(&more, digest, "points for level 1's", "a point added");
    let mut longer = points.clone();
    longer[0].push(FEE::one());
    refused(&longer, digest, "coordinates", "a coordinate added");

    let other = digested(&program, WlfmRate::Two, [8u8; 32]);
    assert_ne!(
        other.artifacts.program_id, build.artifacts.program_id,
        "the identity is the statement's"
    );
    let e = check_digested(&other.artifacts, &points, digest).expect_err("another statement");
    assert!(e.contains(differs), "another statement: {e}");
}

/// ⛔ Two tables' points swapped where they differ: tables of one height in
/// one group share their reduced point, so the swap is made over a level cut
/// into several groups (one fork, so one point, each): every chip cut into
/// tables of four rows, one stacked polynomial a group, under a small stack
/// cap (the first of a few caps at which two tables of one height sit at
/// different points). The swap reaches the digest (the height check passes)
/// and the digest refuses it. It cannot skip: the pair is asserted.
#[test]
fn two_tables_points_of_one_height_swapped_are_refused_by_the_digest() {
    let _small = test_format::set(Some(12));
    let _groups = test_format::set_group_polys(1);
    let _chunks = test_format::set_chunk_log(2);
    let program = honest();
    let mut tried = Vec::new();
    for log in [8usize, 7, 9, 6, 10] {
        let _stack = test_format::set_stack_log(log);
        // A cap this program cannot be laid out under is passed over.
        let Ok((build, proof)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let build = digested(&program, WlfmRate::Two, STATEMENT);
            let proof = prove(&program, &build);
            (build, proof)
        })) else {
            tried.push((log, 0, 0));
            continue;
        };
        let groups = build.artifacts.sizes.len();
        let points = points_of(&build, &proof);
        let heights: Vec<usize> = points.iter().map(Vec::len).collect();
        let Some((a, b)) = (0..points.len())
            .flat_map(|a| (a + 1..points.len()).map(move |b| (a, b)))
            .find(|&(a, b)| heights[a] == heights[b] && points[a] != points[b])
        else {
            tried.push((log, groups, points.len()));
            continue;
        };
        let child = child_of(&build, proof.public_words.len());
        let words = leg_words(&child, &proof).expect("the leg");
        let digest = &words[proof.public_words.len()..];
        check_digested(&build.artifacts, &points, digest).expect("the honest points");
        let mut swapped = points.clone();
        swapped.swap(a, b);
        let e = check_digested(&build.artifacts, &swapped, digest).expect_err("the points swapped");
        assert!(e.contains("the published columns digest differs"), "{e}");
        println!(
            "DIGESTED SWAP: tables {a} and {b} (2^{} rows) of {} tables in {groups} groups, \
             stack cap 2^{log}",
            heights[a],
            points.len()
        );
        return;
    }
    panic!(
        "no two tables of one height at different points at any cap tried (cap, groups, \
         tables): {tried:?}"
    );
}

/// ⛔ The host's check reads every instruction column of every table: one
/// cell of any one of its derived columns changed (each table the digest
/// takes, each of its columns, in turn), and the honest digest is refused.
#[test]
fn one_cell_of_any_hosts_column_changed_is_refused() {
    use multilinear::mle::Mle;
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let proof = prove(&program, &build);
    let child = child_of(&build, proof.public_words.len());
    let words = leg_words(&child, &proof).expect("the leg");
    let digest = &words[proof.public_words.len()..];
    let points = points_of(&build, &proof);
    let tables = build.artifacts.digested_tables();
    let mut a = build.artifacts.clone();
    let mut columns = 0usize;
    for (k, &(t, _, count)) in tables.iter().enumerate() {
        for c in 0..count {
            let honest = a.evaluated[t][c].clone();
            let mut cells = honest.evals().to_vec();
            let row = (7 * c + 3 * k) % cells.len();
            cells[row] += FE::one();
            a.evaluated[t][c] = Mle::new(cells).expect("a column");
            let e =
                check_digested(&a, &points, digest).expect_err("one cell of a host column changed");
            assert!(
                e.contains("the published columns digest differs"),
                "table {t} column {c}: {e}"
            );
            a.evaluated[t][c] = honest;
            columns += 1;
        }
    }
    check_digested(&a, &points, digest).expect("every column restored");
    assert!(columns > tables.len(), "tables of several columns");
    println!(
        "DIGESTED CELLS: {columns} columns over {} tables, each refused with one cell changed",
        tables.len()
    );
}

/// ★ THE CHECK IS LOAD-BEARING. A forged program of the honest one's shape
/// (one constant changed) has the honest digested identity; its proof
/// verifies against its own columns, and the honest leg executes its arena
/// with nothing in-guest refusing it. Only the host's check, which evaluates
/// the honest columns, refuses it.
#[test]
fn a_forged_digested_level_passes_its_leg_and_only_the_hosts_check_refuses_it() {
    let _small = test_format::set(Some(12));
    let honest_build = digested(&honest(), WlfmRate::Two, STATEMENT);
    let forged_program = forged();
    let forged_build = digested(&forged_program, WlfmRate::Two, STATEMENT);
    assert_eq!(
        forged_build.artifacts.program_id, honest_build.artifacts.program_id,
        "a digested identity holds no column"
    );
    let proof = prove(&forged_program, &forged_build);
    assert!(
        verify_wlfm(&honest_build.artifacts, &proof, &proof.public_words).is_err(),
        "the honest columns refuse the forgery natively"
    );
    let child = child_of(&honest_build, proof.public_words.len());
    let words = leg_words(&child, &proof)
        .unwrap_or_else(|e| panic!("the honest leg executes the forged level: {e}"));
    let top = proof.public_words.len();
    let points = points_of(&honest_build, &proof);
    check_digested(&forged_build.artifacts, &points, &words[top..])
        .expect("the forged columns match their own digest");
    let e = check_digested(&honest_build.artifacts, &points, &words[top..])
        .expect_err("the host's check refuses the forgery");
    assert!(e.contains("the published columns digest differs"), "{e}");
}

/// ⛔ The prover's own check of a digested level's claims against its own
/// columns: the honest proof's claims match the honest columns; a forged
/// proof's (a program of the same shape, one constant changed, so a trace
/// whose prefix is not the honest program's) are refused against the honest
/// columns and match the forged program's own; claims for fewer tables, or a
/// table's columns missing, are refused by their count.
#[test]
fn the_provers_own_columns_refuse_a_trace_whose_prefix_is_not_its_programs() {
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let shape = build.artifacts.without_columns();
    let proof = prove(&program, &build);
    let claims = wlfm_reduced_claims(&shape, &proof).expect("the honest replay");
    check_claims_against_columns(&shape, &build.artifacts.evaluated, &claims)
        .unwrap_or_else(|e| panic!("the honest claims: {e}"));

    let forged_program = forged();
    let forged_build = digested(&forged_program, WlfmRate::Two, STATEMENT);
    let forgery = prove(&forged_program, &forged_build);
    let forged_claims = wlfm_reduced_claims(&shape, &forgery).expect("the forged replay");
    let e = check_claims_against_columns(&shape, &build.artifacts.evaluated, &forged_claims)
        .expect_err("a trace whose prefix is not the program's");
    assert!(e.contains("is not its program's"), "{e}");
    check_claims_against_columns(&shape, &forged_build.artifacts.evaluated, &forged_claims)
        .unwrap_or_else(|e| panic!("the forged program's own columns: {e}"));

    let e = check_claims_against_columns(&shape, &build.artifacts.evaluated, &claims[1..])
        .expect_err("claims for fewer tables");
    assert!(e.contains("reduced claims for"), "{e}");
    let (table, _, _) = shape.digested_tables()[0];
    let mut missing = build.artifacts.evaluated.clone();
    missing[table].pop();
    let e = check_claims_against_columns(&shape, &missing, &claims)
        .expect_err("a table's column missing");
    assert!(e.contains("the prover holds"), "{e}");
}

/// ⛔ A leg whose digest is not the one the host computes (a test's fault)
/// executes the honest arena, and the host's check, which covers every table
/// and column at its point, refuses what it publishes: a table other than
/// the first with its last column left out, a table left out whole, a
/// table's point with its coordinates reversed, two columns of a table
/// swapped, and every value read from cells other than the ones the walk
/// checks (an arena of their own, holding values other than the walk's).
#[test]
fn every_fault_of_the_legs_digest_is_refused_by_the_host() {
    use faults::DigestFault as D;
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let proof = prove(&program, &build);
    let child = child_of(&build, proof.public_words.len());
    let points = points_of(&build, &proof);
    let honest_digest = faulted_digest(&child, &proof, D::None, None).expect("the honest leg");
    check_digested(&build.artifacts, &points, &honest_digest).expect("the honest digest");
    let tables = build.artifacts.digested_tables();
    let last = tables.len() - 1;
    assert!(last > 0, "a table other than the first");
    let tall = points
        .iter()
        .position(|p| p.len() >= 2)
        .expect("a point of two coordinates or more");
    let wide = tables
        .iter()
        .position(|&(_, _, count)| count >= 2)
        .expect("a table of two columns or more");
    let claims = wlfm_reduced_claims(&build.artifacts.without_columns(), &proof).expect("replay");
    let others: Vec<LfmWord> = claims
        .iter()
        .flat_map(|(_, values)| values.iter().map(|v| ext_word(&(*v + FEE::one()))))
        .collect();
    for (fault, fresh, what) in [
        (
            D::OmitColumn(last),
            None,
            "the last table's last column left out",
        ),
        (D::OmitTable(last), None, "the last table left out"),
        (D::OmitTable(0), None, "the first table left out"),
        (D::WrongPoint(tall), None, "a point's coordinates reversed"),
        (D::SwapColumns(wide), None, "two columns swapped"),
        (
            D::FreshValues,
            Some(others),
            "values read from cells other than the walk's",
        ),
    ] {
        let digest = faulted_digest(&child, &proof, fault, fresh)
            .unwrap_or_else(|e| panic!("{what}: the faulted leg executes: {e}"));
        assert_ne!(digest, honest_digest, "{what}: the fault moves the digest");
        let e = check_digested(&build.artifacts, &points, &digest).expect_err(what);
        assert!(
            e.contains("the published columns digest differs"),
            "{what}: {e}"
        );
    }
}

/// ★ Why the leg digests the cells its walk checks: under a fault that reads
/// the digest's values from an arena of their own, a forged level (one
/// constant changed, the honest shape) executes in the honest leg with that
/// arena holding the HONEST columns' values at the points, and the host's
/// check accepts the forgery. The leg as built digests the walk's own cells
/// (the source pin in
/// [`one_constant_selects_the_default_binding_and_its_verifier_reads_no_knob`]
/// holds those lines), and the same forgery is refused.
#[test]
fn a_leg_that_digests_other_cells_than_it_checks_would_let_a_forgery_through() {
    use faults::DigestFault as D;
    let _small = test_format::set(Some(12));
    let honest_build = digested(&honest(), WlfmRate::Two, STATEMENT);
    let forged_program = forged();
    let forged_build = digested(&forged_program, WlfmRate::Two, STATEMENT);
    let forgery = prove(&forged_program, &forged_build);
    let child = child_of(&honest_build, forgery.public_words.len());
    let points = points_of(&honest_build, &forgery);
    let tables = honest_build.artifacts.digested_tables();
    let honest_values: Vec<LfmWord> = tables
        .iter()
        .zip(&points)
        .flat_map(|(&(t, _, _), point)| {
            evaluate_columns_at(&honest_build.artifacts.evaluated[t], point)
                .expect("the honest columns at a point")
                .iter()
                .map(ext_word)
                .collect::<Vec<_>>()
        })
        .collect();
    let detached = faulted_digest(&child, &forgery, D::FreshValues, Some(honest_values))
        .expect("the detached leg executes the forgery");
    check_digested(&honest_build.artifacts, &points, &detached)
        .expect("a digest detached from the walk lets the forgery through");
    let built = faulted_digest(&child, &forgery, D::None, None).expect("the leg as built");
    let e = check_digested(&honest_build.artifacts, &points, &built)
        .expect_err("the leg as built digests the forged values");
    assert!(e.contains("the published columns digest differs"), "{e}");
}

/// ⛔ Who may verify a digested child: the levels' leg refuses one bound to
/// no statement, one under Poseidon1 and an evaluated one; every public
/// emitter (the bare leg, the leg program, the marked leg program) refuses a
/// digested child: only the levels' leg program, whose digest words the
/// levels' verifier compares, may verify one; the commit refuses an unbound
/// digested prebuild, and a bound stacked one cannot exist.
#[test]
fn a_digested_child_is_verified_only_by_a_leg_that_publishes_its_digest() {
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let mut unbound = child_of(&build, 4);
    unbound.artifacts.bound = None;
    let e = levels_leg_program(&unbound).expect_err("an unbound digested child");
    assert!(e.contains("bound to no statement"), "{e}");
    let mut p1 = child_of(&build, 4);
    p1.artifacts.family = WlfmFamily::P1;
    let e = levels_leg_program(&p1).expect_err("a Poseidon1 digested child");
    assert!(e.contains("BLAKE3 alone"), "{e}");
    let mut evaluated = child_of(&build, 4);
    evaluated.artifacts.prep = WlfmPrep::Evaluated;
    evaluated.artifacts.bound = None;
    let e = levels_leg_program(&evaluated).expect_err("an evaluated child");
    assert!(e.contains("not evaluated"), "{e}");
    let mut b = wlfm_leg_builder(WlfmFamily::B3);
    let arena = b.declare_arena(0);
    let child = child_of(&build, 4);
    let e = emit_wlfm_leg(&mut b, &child, arena)
        .err()
        .expect("the bare emitter refuses a digested child");
    assert!(e.contains("only the levels' verifier compares"), "{e}");
    let e = wlfm_leg_program(&child).expect_err("the public leg program");
    assert!(e.contains("only the levels' verifier compares"), "{e}");
    let e = wlfm_leg_program_marked(&child).expect_err("the public marked leg program");
    assert!(e.contains("only the levels' verifier compares"), "{e}");
    levels_leg_program(&child).expect("the levels' leg program");
    levels_leg_program_marked(&child).expect("the levels' marked leg program");

    let pre = prepare_wlfm(&program, HASHER, WlfmRate::Two, digested_levers()).expect("prepared");
    let e = pre
        .commit(StackPlace::Host)
        .err()
        .expect("an unbound digested prebuild");
    assert!(e.contains("bound to no statement"), "{e}");
    let mut stacked = prepare_wlfm(
        &program,
        HASHER,
        WlfmRate::Two,
        WlfmLevers::with_family(WlfmFamily::B3),
    )
    .expect("prepared");
    assert!(
        stacked.bind(STATEMENT).is_err(),
        "a stacked prebuild binds no statement"
    );
}

/// ★ A last level bound to a statement ([`WlfmPrep::EvaluatedBound`], the last
/// level of a digested chain): its identity holds no column digest, so a
/// forged program of the same shape bound to the same statement has the same
/// identity, and the host's evaluation of its own columns at the tables'
/// points is what refuses the forgery's proof. Its identity is another than
/// the evaluated level's of the same program, and another statement gives
/// another identity. Refused unbound, and refused by the leg as a child.
#[test]
fn a_bound_last_level_is_bound_to_its_program_by_the_hosts_evaluation() {
    let _small = test_format::set(Some(12));
    let bound_levers = WlfmLevers {
        prep: WlfmPrep::EvaluatedBound,
        ..WlfmLevers::with_family(WlfmFamily::B3)
    };
    let bound = |program: &LfmProgram, statement: [u8; 32]| -> WlfmBuild {
        let mut pre = prepare_wlfm(program, HASHER, WlfmRate::Two, bound_levers)
            .unwrap_or_else(|e| panic!("the bound prebuild: {e}"));
        pre.bind(statement).expect("a bound prebuild binds");
        pre.commit(StackPlace::Host)
            .unwrap_or_else(|e| panic!("the bound build: {e}"))
    };
    let program = honest();
    let build = bound(&program, STATEMENT);
    assert!(build.artifacts.stacks.is_empty() && !build.artifacts.evaluated.is_empty());
    let proof = prove(&program, &build);
    verify_wlfm(&build.artifacts, &proof, &proof.public_words)
        .unwrap_or_else(|e| panic!("the host verifies the bound level: {e}"));
    let evaluated = prepare_wlfm(
        &program,
        HASHER,
        WlfmRate::Two,
        WlfmLevers {
            prep: WlfmPrep::Evaluated,
            ..WlfmLevers::with_family(WlfmFamily::B3)
        },
    )
    .expect("prepared")
    .commit(StackPlace::Host)
    .expect("the evaluated build");
    assert_ne!(evaluated.artifacts.program_id, build.artifacts.program_id);
    assert_ne!(
        bound(&program, [8u8; 32]).artifacts.program_id,
        build.artifacts.program_id,
        "the identity is the statement's"
    );
    let forged_program = forged();
    let forged_build = bound(&forged_program, STATEMENT);
    assert_eq!(
        forged_build.artifacts.program_id, build.artifacts.program_id,
        "a bound identity holds no column"
    );
    let forgery = prove(&forged_program, &forged_build);
    verify_wlfm(&forged_build.artifacts, &forgery, &forgery.public_words)
        .expect("the forgery verifies against its own columns");
    let e = verify_wlfm(&build.artifacts, &forgery, &forgery.public_words)
        .expect_err("the host's columns refuse the forgery");
    println!("BOUND LAST LEVEL FORGERY REFUSED: {e}");

    let pre = prepare_wlfm(&program, HASHER, WlfmRate::Two, bound_levers).expect("prepared");
    let e = pre
        .commit(StackPlace::Host)
        .err()
        .expect("an unbound prebuild");
    assert!(e.contains("bound to no statement"), "{e}");
    let e = levels_leg_program(&child_of(&build, 4)).expect_err("a bound child");
    assert!(e.contains("not evaluated"), "{e}");
}

/// ★ A points file (version 4) round-trips its proof and its points; each
/// binding's reader refuses the other's version by name, and the points
/// reader the retired versions 3 (the same layout before the sampler's range
/// test by division) and 2 (before the lean tail rule).
#[test]
fn a_points_file_carries_the_points_and_each_reader_refuses_the_other() {
    use super::last_level::{
        LAST_WIRE_DEFAULT, LastLevel, last_level_file, last_level_file_with_points,
        read_last_level_file, read_last_level_file_with_points,
    };
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let proof = prove(&program, &build);
    let points = points_of(&build, &proof);
    let format = LastLevel::OFF;
    let v4 = last_level_file_with_points(&proof, &points, format, LAST_WIRE_DEFAULT)
        .expect("a version-4 file");
    assert_eq!(v4[4], 4, "the points file's version byte");
    let (read, read_points) =
        read_last_level_file_with_points(&v4, format).expect("the version-4 reader");
    assert_eq!(read_points, points);
    assert!(
        last_level_file_with_points(&read, &read_points, format, LAST_WIRE_DEFAULT)
            .expect("the file again")
            == v4,
        "the same proof and points, byte for byte"
    );
    verify_wlfm(&build.artifacts, &read, &read.public_words)
        .unwrap_or_else(|e| panic!("the read proof verifies: {e}"));
    let e = read_last_level_file(&v4, format).expect_err("the version-1 reader");
    assert!(
        e.contains("last-level file version 4, this verifier reads 1"),
        "{e}"
    );
    let v1 = last_level_file(&proof, format, LAST_WIRE_DEFAULT).expect("a version-1 file");
    let e = read_last_level_file_with_points(&v1, format).expect_err("the version-4 reader");
    assert!(
        e.contains("last-level file version 1, this verifier reads 4"),
        "{e}"
    );
    // Files of the retired versions: the same bytes with version 3, then 2.
    let mut v3 = v4.clone();
    v3[4] = 3;
    let e = read_last_level_file_with_points(&v3, format).expect_err("a retired version");
    assert!(
        e.contains("last-level file version 3, this verifier reads 4")
            && e.contains("range on 32-bit decompositions (retired)"),
        "{e}"
    );
    let mut v2 = v4.clone();
    v2[4] = 2;
    let e = read_last_level_file_with_points(&v2, format).expect_err("a retired version");
    assert!(
        e.contains("last-level file version 2, this verifier reads 4")
            && e.contains("cut before the tail rule (retired)"),
        "{e}"
    );
}

/// ⛔ The levels' leg program, the one entry that emits a digested child's
/// leg (whose digest words bind nothing until a verifier compares them), is
/// reached from the levels' driver and verifier alone, and the one function
/// that handed its level out (`derive_levels_bound`) exists in tests only.
/// Read from the source tree, comments left out:
/// - the two entries are `pub(crate)`, and `derive_levels_bound` is
///   `pub(crate)` under `cfg(test)`;
/// - outside the test files, the bare names (a call, an import, an alias, a
///   value: any mention) appear in `wlfm_leg.rs` (the definitions and the
///   public entries' refusal text) and `levels.rs` (the import and four
///   calls), and `derive_levels_bound` in `levels.rs` alone (its definition);
/// - every test file that names them is a module declared under a test `cfg`.
#[test]
fn only_the_levels_call_the_digesting_leg_program() {
    const LEG: &str = include_str!("wlfm_leg.rs");
    const LEVELS: &str = include_str!("levels.rs");
    const MOD: &str = include_str!("mod.rs");
    for (file, src, item) in [
        ("wlfm_leg.rs", LEG, "\npub(crate) fn levels_leg_program("),
        (
            "wlfm_leg.rs",
            LEG,
            "\npub(crate) fn levels_leg_program_marked(",
        ),
        (
            "levels.rs",
            LEVELS,
            "\n#[cfg(test)]\npub(crate) fn derive_levels_bound(",
        ),
    ] {
        assert_eq!(src.matches(item).count(), 1, "{file} holds `{item}` once");
    }
    let code = |src: &str, name: &str| -> usize {
        src.lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .map(|l| l.matches(name).count())
            .sum()
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut named: Vec<(String, usize, usize)> = Vec::new();
    let mut tests: Vec<String> = Vec::new();
    let mut dirs = vec![root.clone()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("the source tree") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.ends_with(".rs") {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("a source file");
            let (leg, derive) = (
                code(&src, "levels_leg_program"),
                code(&src, "derive_levels_bound"),
            );
            if leg + derive == 0 {
                continue;
            }
            let file = path
                .strip_prefix(&root)
                .expect("under src")
                .display()
                .to_string();
            if name.ends_with("_tests.rs") || name == "tests.rs" {
                tests.push(file);
            } else {
                named.push((file, leg, derive));
            }
        }
    }
    named.sort();
    assert_eq!(
        named,
        [
            ("lfm/levels.rs".to_string(), 6, 1),
            ("lfm/wlfm_leg.rs".to_string(), 3, 0)
        ],
        "outside the tests: (file, mentions of levels_leg_program*, of derive_levels_bound)"
    );
    // Each test file that names them is an `lfm` module under a test cfg.
    for file in &tests {
        let module = file
            .strip_prefix("lfm/")
            .and_then(|f| f.strip_suffix(".rs"))
            .unwrap_or_else(|| panic!("{file}: a test file outside lfm names them"));
        let at = MOD
            .find(&format!("mod {module};"))
            .unwrap_or_else(|| panic!("lfm/mod.rs declares {module}"));
        let previous = MOD[..at]
            .trim_end_matches("pub(crate) ")
            .trim_end()
            .lines()
            .last()
            .unwrap_or("");
        assert!(
            previous.starts_with("#[cfg(") && previous.contains("test"),
            "{module} is declared under a test cfg: `{previous}`"
        );
    }
    assert!(!tests.is_empty(), "the tests that name them were seen");
}

/// ★ One constant selects the default entries' binding, and the evaluation
/// binding's verifier path reads no knob. Read from the source, whitespace
/// collapsed:
/// - the default prover, the default verifier and the default file writer
///   each pass [`super::levels::DEFAULT_BLOCK_BINDING`], the evaluation
///   binding;
/// - the binding-taking verifier reads a version-4 file for the evaluation
///   binding, and its body refuses the process's format knobs, derives the
///   verifier's plan and calls the digested body with the file's points;
/// - the digested body derives level 1 bound to the plan's id in pieces
///   (never the whole program or its columns; the file's points checked
///   before anything is folded), runs the host's comparison before it
///   derives level 2, verifies the last proof against level 2 and reads the
///   block's claim off the words before the digest;
/// - the prover checks level 1's replayed claims against its own level-1
///   columns beside level 2, and their digest against level 2's words;
/// - the switches that leave the host's check out, forge a level, fault
///   the leg's digest or the derivation in pieces, and run the count pass on
///   the caller's thread exist in tests only (each under `cfg(test)`);
/// - no function on the path reads a knob.
#[test]
fn one_constant_selects_the_default_binding_and_its_verifier_reads_no_knob() {
    use super::levels::DEFAULT_BLOCK_BINDING;
    assert_eq!(DEFAULT_BLOCK_BINDING, Level1Binding::Evaluated);
    let src = include_str!("levels.rs");
    const LEG: &str = include_str!("wlfm_leg.rs");
    let body = |name: &str| -> String {
        let at = src
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("levels.rs defines {name}"));
        let rest = &src[at..];
        let end = rest.find("\n}\n").expect("a body's end");
        rest[..end].split_whitespace().collect::<Vec<_>>().join(" ")
    };
    for (function, call) in [
        (
            "prove_blake3_block_levels",
            "prove_blake3_block_levels_as(elf, input, DEFAULT_BLOCK_BINDING)",
        ),
        (
            "verify_blake3_block_levels_file",
            "verify_blake3_block_levels_file_as(elf, statement, file, DEFAULT_BLOCK_BINDING)",
        ),
        (
            "blake3_block_last_level_file",
            "block_last_level_file(run, DEFAULT_BLOCK_BINDING)",
        ),
        (
            "verify_blake3_block_levels_file_as",
            "read_last_level_file_with_points(file, DEFAULT_BLOCK_LAST)?",
        ),
        (
            "verify_blake3_block_levels_file_as",
            "verify_block_levels_pinned_digested(",
        ),
        (
            "verify_block_levels_pinned_digested",
            "check_process_format(family, last_level)?;",
        ),
        (
            "verify_block_levels_pinned_digested",
            "check_binding(Level1Binding::Evaluated, family, stop)?;",
        ),
        (
            "verify_block_levels_pinned_digested",
            "verifier_level_plan(",
        ),
        (
            "verify_block_levels_pinned_digested",
            "verify_levels_digested(&plan, family, stop, last_level, last, points)",
        ),
        (
            "verify_levels_digested",
            "level1_in_pieces(plan, family, stop, last_level, points, &mut lap)?;",
        ),
        (
            "level1_in_pieces",
            "bound_of(Level1Binding::Evaluated, plan)",
        ),
        (
            "level1_in_pieces",
            "super::wlfm::check_digested_points(&build.artifacts, points)?;",
        ),
        (
            "verify_levels_digested",
            "super::wlfm::compare_digested(&level1.artifacts, &tables, points, &values, &published)?;",
        ),
        (
            "verify_levels_digested",
            "verify_wlfm(&level2.artifacts, last, &last.public_words)",
        ),
        (
            "verify_levels_digested",
            "top_claims(plan, &last.public_words[..top])",
        ),
        (
            "verify_levels_digested",
            "#[cfg(not(test))] let skip = false;",
        ),
        // The bound entry is the levels driver with the greedy lean tail off;
        // the driver holds the checks.
        (
            "prove_block_levels_bound",
            "prove_block_levels_with( elf, input, base_options, format, options, family, stop, beside, build_beside, binding, false, )",
        ),
        (
            "prove_block_levels_with",
            "let columns = std::mem::take(&mut levels[0].build.artifacts.evaluated);",
        ),
        (
            "prove_block_levels_with",
            "super::wlfm::check_claims_against_columns(&shape, &columns, &claims)",
        ),
        ("prove_block_levels_with", "level1_points_checked("),
        (
            "prove_block_levels_with",
            "#[cfg(not(test))] let digest_checked = true;",
        ),
    ] {
        assert!(
            body(function).contains(call),
            "{function} must contain `{call}`"
        );
    }
    // The leg digests the cells its walk checks: each table's point is the
    // walk's, and each value the walk's cell at the column's target; only a
    // test's fault, under `cfg(test)`, moves either.
    let leg: String = LEG.split_whitespace().collect::<Vec<_>>().join(" ");
    for line in [
        "let point: Vec<Ext> = walk.points[slot].clone();",
        ".map(|&target| walk.values[column_at + target])",
        "for coordinate in point { d.absorb_ext(b, coordinate); }",
        "for value in values { d.absorb_ext(b, value); }",
        "#[cfg(not(test))] let omitted = false;",
    ] {
        assert_eq!(
            leg.matches(line).count(),
            1,
            "wlfm_leg.rs holds `{line}` once"
        );
    }
    let digested = body("verify_levels_digested");
    let check = digested.find("compare_digested(").expect("the check");
    let level2 = digested.find("levels_leg_program(").expect("level 2");
    assert!(
        check < level2,
        "the host's check runs before level 2 is derived"
    );
    // Level 1 is derived in pieces: the verifier's path holds neither the
    // whole program nor its columns, and checks the file's points before it
    // folds anything.
    let pieces = body("level1_in_pieces");
    for whole in [
        "closed_block_program(",
        "check_digested(",
        "build_level_bound(",
    ] {
        assert!(
            !pieces.contains(whole),
            "the verifier's level 1 calls {whole}"
        );
    }
    for whole in ["closed_block_program(", "check_digested("] {
        assert!(
            !digested.contains(whole),
            "the verifier's level 1 calls {whole}"
        );
    }
    // The whole build the digested body makes is level 2's, after its leg.
    assert_eq!(digested.matches("build_level_bound(").count(), 1);
    assert!(
        digested.find("build_level_bound(") > Some(level2),
        "the digested body builds level 2 alone whole"
    );
    let points = pieces
        .find("check_digested_points(")
        .expect("the points check");
    let fold = pieces
        .find("emit_closed_block_parts(")
        .expect("the fold pass");
    assert!(points < fold, "the points are checked before the fold pass");
    // ⛔ The test-only switches (the host's check left out, a level forged,
    // the leg's digest fault; thread-local, the prover's carried onto its
    // threads) are compiled into tests alone: each definition and each use is
    // under `cfg(test)`, and each name appears nowhere else.
    for (file, src, item, count) in [
        ("levels.rs", src, "pub(crate) mod test_hooks", 1),
        ("levels.rs", src, "pub(crate) fn forged_for_test", 1),
        (
            "levels.rs",
            src,
            "let skip = test_hooks::get().skip_digested_check;",
            1,
        ),
        ("levels.rs", src, "let fault = test_hooks::get().pieces;", 1),
        ("levels.rs", src, "let count_workers = 1;", 1),
        (
            "levels.rs",
            src,
            "let carried = test_hooks::Carried::capture();",
            1,
        ),
        ("levels.rs", src, "let _hooks = carried.install();", 2),
        (
            "levels.rs",
            src,
            "let program = match level1_program_fault_for_test(program)",
            1,
        ),
        (
            "levels.rs",
            src,
            "let program = match test_hooks::get().forge_level",
            1,
        ),
        ("levels.rs", src, "fn corrupt_a_cell_for_test(", 1),
        ("levels.rs", src, "let columns = match columns {", 1),
        ("wlfm_leg.rs", LEG, "pub(crate) mod faults", 1),
        (
            "wlfm_leg.rs",
            LEG,
            "let digest_fault = faults::get_digest();",
            1,
        ),
        ("wlfm_leg.rs", LEG, "let (point, values, omitted) = {", 1),
        ("wlfm_leg.rs", LEG, "let fresh_arena =", 1),
    ] {
        let found: Vec<usize> = src.match_indices(item).map(|(at, _)| at).collect();
        assert_eq!(found.len(), count, "{file}: `{item}` {count} time(s)");
        for at in found {
            let before = src[..at].trim_end_matches([' ', '\t']);
            let previous = before
                .strip_suffix('\n')
                .and_then(|b| b.lines().last())
                .unwrap_or("");
            assert_eq!(
                previous.trim(),
                "#[cfg(test)]",
                "{file}: `{item}` is under cfg(test)"
            );
        }
    }
    // The one process cell the derivation in pieces reads: the `LFM_HASH`
    // split, as `compile` reads it for the whole program; the public entries
    // refuse a process whose split word is set (`check_process_format`).
    assert_eq!(
        body("level1_in_pieces")
            .matches("super::chunking::HashChunking::for_process(")
            .count(),
        1,
        "level1_in_pieces reads the hash split once"
    );
    assert!(
        body("check_process_format").contains("LFM_HASH_SPLIT")
            || body("check_process_format").contains("hash_split"),
        "the public entries refuse a set hash split"
    );
    // Any other use of a switch outside a test item would not compile: the
    // definitions above exist only under `cfg(test)` (the lint's non-test
    // passes build the lib without them).
    let knobs = [
        "share_inverse()",
        "cap_mux()",
        "b3_base_",
        "std::env",
        "last_level(",
        "last_wire(",
        "plan_lean()",
    ];
    let reads = |b: &str, knob: &str| {
        b.match_indices(knob).any(|(at, _)| {
            !b[..at].ends_with(|c: char| c == '.' || c == '_' || c.is_ascii_alphanumeric())
        })
    };
    for function in [
        "verify_blake3_block_levels_file_as",
        "verify_block_levels_pinned_digested",
        "verify_levels_digested",
        "level1_in_pieces",
        "build_level_shape",
        "derive_levels_bound",
        "build_level_bound",
        "prepare_as_level_bound",
        "check_binding",
        "bound_of",
        "child_of_build",
    ] {
        let b = body(function);
        for knob in knobs {
            assert!(!reads(&b, knob), "{function} reads {knob}");
        }
    }
}

/// ★ A bound level's shape from its program's rows alone is its build's:
/// on the default fixture's two levels, the artifacts built from the rows
/// equal the whole build's without its columns, field by field, identity
/// included.
#[test]
fn a_bound_levels_shape_from_its_rows_is_its_builds() {
    use super::levels::{
        DEFAULT_BLOCK_LAST, LevelStop, build_level_bound, build_level_shape, child_of, level_rounds,
    };
    use super::wlfm::{ProgramRows, WlfmFamily};
    let plan = super::whir_block::words_tests::default_level_1_fixture_plan();
    let at = |index| (LevelStop::DEFAULT, index);
    let program = plan.closed_block_program().expect("level 1");
    let rows = ProgramRows::of(&program);
    let rounds = level_rounds(&plan);
    let bound = Some(*plan.id());
    let shaped = build_level_shape(
        &rows,
        WlfmFamily::B3,
        rounds,
        at(1),
        DEFAULT_BLOCK_LAST,
        bound,
    )
    .expect("level 1's shape");
    let level1 = build_level_bound(
        program,
        WlfmFamily::B3,
        rounds,
        true,
        at(1),
        DEFAULT_BLOCK_LAST,
        bound,
    )
    .expect("level 1");
    let whole = level1.build.artifacts.without_columns();
    assert_eq!(format!("{whole:?}"), format!("{:?}", shaped.artifacts));
    assert_eq!(whole.program_id, shaped.artifacts.program_id);
    let child = child_of(&plan, &level1);
    drop(level1);
    let program = super::wlfm_leg::levels_leg_program(&child).expect("level 2");
    let rows = ProgramRows::of(&program);
    let rounds = child.artifacts.rounds;
    let bound = child.artifacts.bound;
    let shaped = build_level_shape(
        &rows,
        WlfmFamily::B3,
        rounds,
        at(2),
        DEFAULT_BLOCK_LAST,
        bound,
    )
    .expect("level 2's shape");
    let level2 = build_level_bound(
        program,
        WlfmFamily::B3,
        rounds,
        true,
        at(2),
        DEFAULT_BLOCK_LAST,
        bound,
    )
    .expect("level 2");
    let whole = level2.build.artifacts.without_columns();
    assert_eq!(format!("{whole:?}"), format!("{:?}", shaped.artifacts));
    assert_eq!(whole.program_id, shaped.artifacts.program_id);
}
