//! Level 1 bound by evaluation: a [`WlfmPrep::Digested`] level, its parent's
//! columns digest ([`super::wlfm_leg`]), the host's check
//! ([`super::wlfm::check_digested`]) and the default block's evaluation
//! binding ([`Level1Binding::Evaluated`]).
//!
//! - In small, on [`super::wlfm_tests`]'s program under BLAKE3: a digested
//!   level proves with no prepared stack and verifies on the host; its leg
//!   executes the proof's arena and publishes the child's words, then the
//!   digest the host computes from its own columns at the replayed points;
//!   each tamper of the check's input is refused by the reason that owns it;
//!   a forged program of the same shape executes in the leg (nothing in-guest
//!   checks its columns) and only the host's check refuses it; a leg that
//!   leaves a column out of its digest is refused by the host.
//! - The file's points as untrusted input.
//! - At the test posture, the default block under the evaluation binding (in
//!   a process of its own, since the default prover installs the process
//!   format): accepted, every tamper refused by the check that owns it, the
//!   other binding's file refused by name, and a level 1 with one assertion
//!   turned into a multiply refused by the host's check — and accepted with
//!   that check left out, so the check is what refuses it.

use crate::tables::types::{FE, FEE};

use super::compiler::LfmProgram;
use super::executor::execute;
use super::levels::Level1Binding;
use super::wlfm::{
    DigestedTable, StackPlace, WlfmBuild, WlfmFamily, WlfmLevers, WlfmPrep, WlfmProof, WlfmRate,
    check_digested, digest_words, digested_columns_digest, evaluate_columns_at, prepare_wlfm,
    test_format, verify_wlfm, wlfm_reduced_claims,
};
use super::wlfm_leg::{
    DIGEST_PUBLIC_WORDS, WlfmChild, emit_wlfm_leg, faults, wlfm_leg_arena, wlfm_leg_builder,
    wlfm_leg_program, wlfm_leg_words,
};
use super::wlfm_tests::{HASHER, forged, honest, prove};
use super::word::LfmWord;

/// The digested tests that emit a leg share the process-wide digest fault
/// ([`faults::set_digest`]): one at a time.
static LEGS: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn legs() -> std::sync::MutexGuard<'static, ()> {
    LEGS.lock().unwrap_or_else(|e| e.into_inner())
}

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
    let leg = wlfm_leg_program(child)?;
    let arena = wlfm_leg_arena(child, proof)?;
    Ok(runs(&leg, arena)?.into_iter().map(|(_, w)| w).collect())
}

/// The replayed points of `proof` over `build`'s shape.
fn points_of(build: &WlfmBuild, proof: &WlfmProof) -> Vec<Vec<FEE>> {
    wlfm_reduced_claims(&build.artifacts.without_columns(), proof)
        .unwrap_or_else(|e| panic!("the replay: {e}"))
        .into_iter()
        .map(|(point, _)| point)
        .collect()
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
    let _legs = legs();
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
/// one coordinate changed, two points of one height swapped, a digest word
/// changed (each: the digest differs), a point left out or added (the
/// count), a coordinate added (the height); and artifacts bound to another
/// statement (another identity, so another digest).
#[test]
fn the_digested_check_refuses_each_tamper_by_its_reason() {
    let _small = test_format::set(Some(12));
    let _legs = legs();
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
    let heights: Vec<usize> = points.iter().map(Vec::len).collect();
    if let Some((a, b)) = (0..points.len())
        .flat_map(|a| (a + 1..points.len()).map(move |b| (a, b)))
        .find(|&(a, b)| heights[a] == heights[b] && points[a] != points[b])
    {
        let mut swapped = points.clone();
        swapped.swap(a, b);
        refused(&swapped, digest, differs, "two tables' points swapped");
    } else {
        println!("DIGESTED SWAP: no two tables of one height at different points here");
    }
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

/// ★ THE CHECK IS LOAD-BEARING. A forged program of the honest one's shape
/// (one constant changed) has the honest digested identity; its proof
/// verifies against its own columns, and the honest leg executes its arena
/// with nothing in-guest refusing it. Only the host's check, which evaluates
/// the honest columns, refuses it.
#[test]
fn a_forged_digested_level_passes_its_leg_and_only_the_hosts_check_refuses_it() {
    let _small = test_format::set(Some(12));
    let _legs = legs();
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

/// ⛔ A leg that leaves one column out of its digest (a test's fault)
/// executes the honest arena, and the host's check, which covers every
/// column, refuses what it publishes.
#[test]
fn a_leg_that_leaves_a_column_out_of_its_digest_is_refused_by_the_host() {
    let _small = test_format::set(Some(12));
    let _legs = legs();
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let proof = prove(&program, &build);
    let child = child_of(&build, proof.public_words.len());
    let top = proof.public_words.len();
    let points = points_of(&build, &proof);
    let words = leg_words(&child, &proof).expect("the honest leg");
    check_digested(&build.artifacts, &points, &words[top..]).expect("the honest digest");
    let short = {
        let _fault = faults::set_digest(faults::DigestFault::OmitColumn);
        leg_words(&child, &proof).expect("the faulted leg executes")
    };
    assert_ne!(short[top..], words[top..], "the fault moves the digest");
    let e = check_digested(&build.artifacts, &points, &short[top..])
        .expect_err("a column left out of the digest");
    assert!(e.contains("the published columns digest differs"), "{e}");
}

/// ⛔ Who may verify a digested child: the leg refuses one bound to no
/// statement, one under Poseidon1 and an evaluated one; the public emitters
/// refuse a digested child (only a program that publishes its digest may
/// verify one); the commit refuses an unbound digested prebuild, and a bound
/// stacked one cannot exist.
#[test]
fn a_digested_child_is_verified_only_by_a_leg_that_publishes_its_digest() {
    let _small = test_format::set(Some(12));
    let _legs = legs();
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let mut unbound = child_of(&build, 4);
    unbound.artifacts.bound = None;
    let e = wlfm_leg_program(&unbound).expect_err("an unbound digested child");
    assert!(e.contains("bound to no statement"), "{e}");
    let mut p1 = child_of(&build, 4);
    p1.artifacts.family = WlfmFamily::P1;
    let e = wlfm_leg_program(&p1).expect_err("a Poseidon1 digested child");
    assert!(e.contains("BLAKE3 alone"), "{e}");
    let mut evaluated = child_of(&build, 4);
    evaluated.artifacts.prep = WlfmPrep::Evaluated;
    evaluated.artifacts.bound = None;
    let e = wlfm_leg_program(&evaluated).expect_err("an evaluated child");
    assert!(e.contains("not evaluated"), "{e}");
    let mut b = wlfm_leg_builder(WlfmFamily::B3);
    let arena = b.declare_arena(0);
    let e = emit_wlfm_leg(&mut b, &child_of(&build, 4), arena)
        .err()
        .expect("the bare emitter refuses a digested child");
    assert!(e.contains("publishes its columns digest"), "{e}");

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

/// ★ A version-2 last-level file round-trips its proof and its points; each
/// binding's reader refuses the other's version by name.
#[test]
fn a_version_2_file_carries_the_points_and_each_reader_refuses_the_other() {
    use super::last_level::{
        LAST_WIRE_DEFAULT, LastLevel, last_level_file, last_level_file_with_points,
        read_last_level_file, read_last_level_file_with_points,
    };
    let _small = test_format::set(Some(12));
    let _legs = legs();
    let program = honest();
    let build = digested(&program, WlfmRate::Two, STATEMENT);
    let proof = prove(&program, &build);
    let points = points_of(&build, &proof);
    let format = LastLevel::OFF;
    let v2 = last_level_file_with_points(&proof, &points, format, LAST_WIRE_DEFAULT)
        .expect("a version-2 file");
    let (read, read_points) =
        read_last_level_file_with_points(&v2, format).expect("the version-2 reader");
    assert_eq!(read_points, points);
    assert!(
        last_level_file_with_points(&read, &read_points, format, LAST_WIRE_DEFAULT)
            .expect("the file again")
            == v2,
        "the same proof and points, byte for byte"
    );
    verify_wlfm(&build.artifacts, &read, &read.public_words)
        .unwrap_or_else(|e| panic!("the read proof verifies: {e}"));
    let e = read_last_level_file(&v2, format).expect_err("the version-1 reader");
    assert!(e.contains("last-level file version 2"), "{e}");
    let v1 = last_level_file(&proof, format, LAST_WIRE_DEFAULT).expect("a version-1 file");
    let e = read_last_level_file_with_points(&v1, format).expect_err("the version-2 reader");
    assert!(
        e.contains("last-level file version 1") && e.contains("reads 2"),
        "{e}"
    );
}

/// ★ The default block under the evaluation binding, at the test posture,
/// in a process of its own ([`the_evaluation_binding_in_its_own_process`]).
#[cfg(feature = "test-security")]
#[test]
fn the_evaluation_binding_accepts_its_block_and_refuses_every_tamper() {
    let (ok, stdout, stderr) = super::default_block_tests::child(
        "lfm::digested_tests::the_evaluation_binding_in_its_own_process",
        &[("DEFAULT_BLOCK_CHILD", "digested".to_string())],
    );
    for line in stdout.lines() {
        if let Some(at) = line.find("DIGESTED BLOCK") {
            println!("{}", &line[at..]);
        }
    }
    assert!(ok, "the digested block's child:\n{stdout}\n{stderr}");
}

/// The verdict's text: `ACCEPTED`, or the refusal.
#[cfg(feature = "test-security")]
fn verdict(r: Result<(), String>) -> String {
    match r {
        Ok(()) => "ACCEPTED".to_string(),
        Err(e) => e,
    }
}

/// Run by [`the_evaluation_binding_accepts_its_block_and_refuses_every_tamper`]:
/// a small block proved by the default prover under the evaluation binding,
/// its file accepted by the default verifier under it; then, sharing that
/// proof, each tamper refused, by its owner's text:
/// - the prepared binding's verifier on the version-2 file, and the
///   evaluation binding's on the proof as a version-1 file: the header;
/// - a point's coordinate changed, two points of one height swapped: the
///   host's check (the digest differs);
/// - a point left out, a coordinate added: the host's check (count, height);
/// - a coordinate at the modulus, a count above the cap, a point cut short:
///   the file's reader;
/// - a digest word changed: the host's check, and with that check left out
///   the last level's own verification (its words are its statement);
/// - the digest's words cut from the last proof: the word count.
///
/// Then level 1 forged (its first zero-divisor assertion made a multiply):
/// the prover proves it, the verifier refuses it at the host's check, and
/// accepts it with that check left out.
#[cfg(feature = "test-security")]
#[test]
#[ignore = "run in a process of its own by the_evaluation_binding_accepts_its_block_and_refuses_every_tamper"]
fn the_evaluation_binding_in_its_own_process() {
    use super::last_level::{
        LAST_WIRE_DEFAULT, last_level_file, last_level_file_with_points,
        read_last_level_file_with_points,
    };
    use super::levels::{
        DEFAULT_BLOCK_LAST, block_last_level_file, prove_blake3_block_levels_as,
        set_level1_forgery_for_test, skip_digested_check_for_test,
        verify_blake3_block_levels_file_as,
    };
    assert_eq!(
        std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
        Ok("digested"),
        "run by its parent"
    );
    const GUEST: &str = "test_commit_4";
    let elf = crate::test_utils::asm_elf_bytes(GUEST);
    let t = std::time::Instant::now();
    let run = prove_blake3_block_levels_as(&elf, &[], Level1Binding::Evaluated)
        .unwrap_or_else(|e| panic!("the default prover proves {GUEST} digested: {e}"));
    let prove_secs = t.elapsed().as_secs_f64();
    assert!(
        run.levels[0].build.artifacts.prep == WlfmPrep::Digested
            && run.proofs[0].prepared.is_empty(),
        "level 1 commits and opens no prepared stack"
    );
    let statement = run.base_proof.statement().to_owned();
    let file = block_last_level_file(&run, Level1Binding::Evaluated).expect("the file");
    assert!(
        block_last_level_file(&run, Level1Binding::Prepared).is_err(),
        "a digested run writes no version-1 file"
    );
    let verify = |file: &[u8]| {
        verdict(verify_blake3_block_levels_file_as(
            &elf,
            statement.view(),
            file,
            Level1Binding::Evaluated,
        ))
    };
    let t = std::time::Instant::now();
    assert_eq!(verify(&file), "ACCEPTED", "the honest file");
    let verify_secs = t.elapsed().as_secs_f64();
    let (proof, points) =
        read_last_level_file_with_points(&file, DEFAULT_BLOCK_LAST).expect("the file reads");
    let top = proof.public_words.len() - DIGEST_PUBLIC_WORDS;
    println!(
        "DIGESTED BLOCK ACCEPTED: file {} bytes · {} points · {} coordinates · level 1 {} \
         prepared openings · prove {prove_secs:.2} s · verify {verify_secs:.2} s",
        file.len(),
        points.len(),
        points.iter().map(Vec::len).sum::<usize>(),
        run.proofs[0].prepared.len()
    );
    let refused = |file: &[u8], why: &str, what: &str| {
        let got = verify(file);
        assert!(got.contains(why), "{what}: {got}");
        println!("DIGESTED BLOCK REFUSED {what}: {got}");
    };
    let with = |proof: &WlfmProof, points: &[Vec<FEE>]| {
        last_level_file_with_points(proof, points, DEFAULT_BLOCK_LAST, LAST_WIRE_DEFAULT)
            .expect("a file")
    };

    // The headers: each binding's reader refuses the other's file.
    let got = verdict(verify_blake3_block_levels_file_as(
        &elf,
        statement.view(),
        &file,
        Level1Binding::Prepared,
    ));
    assert!(got.contains("last-level file version 2"), "{got}");
    let v1 = last_level_file(&proof, DEFAULT_BLOCK_LAST, LAST_WIRE_DEFAULT).expect("v1");
    refused(&v1, "last-level file version 1", "the version-1 file");

    // The host's check.
    let differs = "the published columns digest differs";
    let mut moved = points.clone();
    moved[0][0] += FEE::one();
    refused(&with(&proof, &moved), differs, "a changed coordinate");
    // Two tables' points swapped: tables of one height share their point
    // here, so the first two tables at different points (refused by the
    // digest when their heights agree, by the height check when not).
    let heights: Vec<usize> = points.iter().map(Vec::len).collect();
    let (a, b) = (0..points.len())
        .flat_map(|a| (a + 1..points.len()).map(move |b| (a, b)))
        .find(|&(a, b)| points[a] != points[b])
        .expect("two level-1 tables at different points");
    let why = if heights[a] == heights[b] {
        differs
    } else {
        "coordinates; the table is"
    };
    let mut swapped = points.clone();
    swapped.swap(a, b);
    refused(&with(&proof, &swapped), why, "two tables' points swapped");
    let shared = (0..points.len())
        .flat_map(|a| (a + 1..points.len()).map(move |b| (a, b)))
        .filter(|&(a, b)| heights[a] == heights[b])
        .all(|(a, b)| points[a] == points[b]);
    println!("DIGESTED BLOCK POINTS: tables of one height share their point: {shared}");
    refused(
        &with(&proof, &points[1..]),
        "points for level 1's",
        "a point left out",
    );
    let mut longer = points.clone();
    longer[0].push(FEE::one());
    refused(&with(&proof, &longer), "coordinates", "a coordinate added");

    // The reader: the points' bytes (header 7, count 4, first point's length 1).
    let mut modulus = file.clone();
    modulus[12..20].copy_from_slice(&0xFFFF_FFFF_0000_0001u64.to_le_bytes());
    refused(
        &modulus,
        "at or above the modulus",
        "a coordinate at the modulus",
    );
    let mut count = file.clone();
    count[7..11].copy_from_slice(&u32::MAX.to_le_bytes());
    refused(&count, "more than any level 1 has", "a count above the cap");
    refused(&file[..12 + 24], "cut short", "a point cut short");

    // A digest word: the host's check, which runs first, refuses it; and
    // with that check left out the last level's own verification still
    // does, since the words are its statement.
    let mut word = proof.clone();
    word.public_words[top].1[0] += FE::one();
    refused(&with(&word, &points), differs, "a changed digest word");
    {
        let _skip = skip_digested_check_for_test();
        refused(
            &with(&word, &points),
            "the last level does not verify",
            "a changed digest word, the host's check left out",
        );
    }
    let mut cut = proof.clone();
    cut.public_words.truncate(top);
    refused(
        &with(&cut, &points),
        "the last level publishes",
        "the digest's words cut",
    );

    // ★ Level 1 forged: one assertion made a multiply, the shape unchanged.
    let forged_run = {
        let _forgery = set_level1_forgery_for_test();
        prove_blake3_block_levels_as(&elf, &[], Level1Binding::Evaluated)
            .unwrap_or_else(|e| panic!("the prover proves the forged level 1: {e}"))
    };
    assert_eq!(
        forged_run.levels[0].build.artifacts.program_id, run.levels[0].build.artifacts.program_id,
        "the forged level 1 has the honest digested identity"
    );
    let forged_file = block_last_level_file(&forged_run, Level1Binding::Evaluated).expect("a file");
    refused(
        &forged_file,
        differs,
        "a level 1 with one instruction changed",
    );
    {
        let _skip = skip_digested_check_for_test();
        assert_eq!(
            verify(&forged_file),
            "ACCEPTED",
            "without the host's check the forged level 1 is accepted: the check is what refuses \
             it"
        );
        println!("DIGESTED BLOCK FORGERY: accepted with the host's check left out");
    }
}

/// ★ One constant selects the default entries' binding, and the evaluation
/// binding's verifier path reads no knob. Read from the source, whitespace
/// collapsed:
/// - the default prover, the default verifier and the default file writer
///   each pass [`super::levels::DEFAULT_BLOCK_BINDING`], today the prepared
///   binding;
/// - the binding-taking verifier reads a version-2 file for the evaluation
///   binding, and its body refuses the process's format knobs, derives the
///   verifier's plan and calls the digested body with the file's points;
/// - the digested body derives level 1 bound to the plan's id, runs the
///   host's check before it derives level 2, verifies the last proof against
///   level 2 and reads the block's claim off the words before the digest;
/// - the switch that leaves the host's check out exists in tests only;
/// - no function on the path reads a knob.
#[test]
fn one_constant_selects_the_default_binding_and_its_verifier_reads_no_knob() {
    use super::levels::DEFAULT_BLOCK_BINDING;
    assert_eq!(DEFAULT_BLOCK_BINDING, Level1Binding::Prepared);
    let src = include_str!("levels.rs");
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
            "bound_of(Level1Binding::Evaluated, plan)",
        ),
        (
            "verify_levels_digested",
            "super::wlfm::check_digested(&level1.build.artifacts, points, &published)?;",
        ),
        (
            "verify_levels_digested",
            "verify_wlfm(&level2.build.artifacts, last, &last.public_words)",
        ),
        (
            "verify_levels_digested",
            "top_claims(plan, &last.public_words[..top])",
        ),
        (
            "verify_levels_digested",
            "#[cfg(not(test))] let skip = false;",
        ),
    ] {
        assert!(
            body(function).contains(call),
            "{function} must contain `{call}`"
        );
    }
    let digested = body("verify_levels_digested");
    let check = digested.find("check_digested(").expect("the check");
    let level2 = digested.find("wlfm_leg_program(").expect("level 2");
    assert!(
        check < level2,
        "the host's check runs before level 2 is derived"
    );
    assert!(
        src.contains("#[cfg(test)]\nstatic SKIP_DIGESTED_CHECK_FOR_TEST"),
        "the check's switch is test-only"
    );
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
