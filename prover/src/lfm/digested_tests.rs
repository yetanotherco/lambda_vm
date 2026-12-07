//! Level 1 bound by evaluation: a [`WlfmPrep::Digested`] level, its parent's
//! columns digest ([`super::wlfm_leg`]), the host's check
//! ([`super::wlfm::check_digested`]) and the default block's evaluation
//! binding ([`super::levels::check_stop`]).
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

use super::wlfm::{
    DIGESTED_COLUMNS_TAG, DIGESTED_TABLE_HEAD, digested_columns_head, digested_table_head,
    evaluate_columns_at,
};
use super::wlfm_leg::faults;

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

/// ⛔ The levels' leg program, the one entry that emits a digested child's
/// leg (whose digest words bind nothing until a verifier compares them), is
/// reached from the levels' and the range chain's drivers and verifiers
/// alone, and the one function that handed its level out
/// (`derive_levels_bound`) exists in tests only.
/// Read from the source tree, comments left out:
/// - the two entries are `pub(crate)`, and `derive_levels_bound` is
///   `pub(crate)` under `cfg(test)`;
/// - outside the test files, the bare names (a call, an import, an alias, a
///   value: any mention) appear in `wlfm_leg.rs` (the definitions and the
///   public entries' refusal text), `levels.rs` (the import and four calls)
///   and `cluster_levels.rs` (the import, the range chain's prover past the
///   join and its tight verifier, which derives each such level's digest at
///   the file's points), and `derive_levels_bound` in `levels.rs` alone (its
///   definition);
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
            ("lfm/cluster_levels.rs".to_string(), 3, 0),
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

/// ★ The default entries bind level 1 by evaluation, and the published
/// file's verifier path reads no knob. Read from the source, whitespace
/// collapsed:
/// - the default prover passes the evaluation binding;
/// - the published file's verifier refuses the process's format words,
///   reads the version-5 header, the group points and the tight body,
///   derives the verifier's plan and calls the digested body with the
///   file's points;
/// - the digested body derives level 1 bound to the plan's id in pieces
///   (never the whole program or its columns; the file's points checked
///   before anything is folded), derives level 1's digest before it derives
///   level 2 (and, on the test-only comparison path, compares it first),
///   decodes the tight last proof with the derived words and digests as its
///   public input, verifies it against level 2 and reads the block's claim
///   off the words before the digest;
/// - the prover checks level 1's replayed claims against its own level-1
///   columns beside level 2, and their digest against level 2's words;
/// - the switches that leave the host's check out, forge a level, fault
///   the leg's digest or the derivation in pieces, and run the count pass on
///   the caller's thread exist in tests only (each under `cfg(test)`);
/// - no function on the path reads a knob.
#[test]
fn one_constant_selects_the_default_binding_and_its_verifier_reads_no_knob() {
    let src = include_str!("levels.rs");
    const LEG: &str = include_str!("wlfm_leg.rs");
    let body = |name: &str| -> String {
        let at = src
            .find(&format!("fn {name}("))
            .or_else(|| src.find(&format!("fn {name}<")))
            .unwrap_or_else(|| panic!("levels.rs defines {name}"));
        let rest = &src[at..];
        let end = rest.find("\n}\n").expect("a body's end");
        rest[..end].split_whitespace().collect::<Vec<_>>().join(" ")
    };
    for (function, call) in [
        ("prove_block_levels_format", "check_stop(stop)?;"),
        (
            "verify_blake3_block_compression",
            "compression_file_parts(file, compression, LAST_FILE_VERSION_COMPRESSION)?",
        ),
        (
            "verify_blake3_block_compression",
            "take_group_point_sets(body, 1, MAX_LEVELS - 1)?",
        ),
        (
            "verify_blake3_block_compression",
            "verifier_level_plan(elf, &format, statement, CapMux::Packed)?",
        ),
        ("verify_blake3_block_compression", "LastProof::Tight(body),"),
        ("verify_levels_with_points", "check_stop(stop)?;"),
        (
            "verify_levels_with_points",
            "LastProof::Tight(_) => digests.extend(super::wlfm::digest_of_values(",
        ),
        (
            "verify_levels_with_points",
            "super::wire::decode_tight(body, &shape, words, state)?",
        ),
        (
            "verify_levels_with_points",
            "level1_with_points(plan, stop, last_level, points[0], grouped, &mut lap)?;",
        ),
        ("level1_with_points", "Some(*plan.id()),"),
        (
            "level1_with_points",
            "super::wlfm::check_digested_points(&build.artifacts, &points)?;",
        ),
        (
            "verify_levels_with_points",
            "&level1.artifacts, &tables, &level1_points, &values, &published(proof, 1)",
        ),
        (
            "verify_levels_with_points",
            "verify_wlfm(&build.artifacts, last, &last.public_words)",
        ),
        (
            "verify_levels_with_points",
            "top_claims(plan, &last.public_words[..top])",
        ),
        // The bound entry is the levels driver with the greedy lean tail off;
        // the driver holds the checks.
        (
            "prove_block_levels",
            "prove_block_levels_with( elf, input, base_options, format, options, stop, beside, build_beside, false, )",
        ),
        (
            "prove_block_levels_format",
            "let columns = std::mem::take(&mut levels[0].build.artifacts.evaluated);",
        ),
        (
            "prove_block_levels_format",
            "super::wlfm::check_claims_against_columns(&shape, &columns, &claims)",
        ),
        ("prove_block_levels_format", "level1_points_checked("),
        (
            "prove_block_levels_format",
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
    let digested = body("verify_levels_with_points");
    let level2 = digested.find("levels_leg_program(").expect("level 2");
    for step in ["compare_digested(", "digest_of_values("] {
        let at = digested.find(step).expect("level 1's digest");
        assert!(at < level2, "`{step}` runs before level 2 is derived");
    }
    // Level 1 is derived in pieces: the verifier's path holds neither the
    // whole program nor its columns, and checks the file's points before it
    // folds anything.
    let pieces = body("level1_with_points");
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
    assert!(!digested.contains("closed_block_program("));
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
            "LastProof::Legacy(proof) if !test_hooks::get().skip_digested_check",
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
        ("levels.rs", src, "let _hooks = carried.install();", 3),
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
    // Any other use of a switch outside a test item would not compile: the
    // definitions above exist only under `cfg(test)` (the lint's non-test
    // passes build the lib without them).
    let knobs = [
        "cap_mux()",
        "b3_base_",
        "std::env",
        "last_level(",
        "plan_lean()",
    ];
    let reads = |b: &str, knob: &str| {
        b.match_indices(knob).any(|(at, _)| {
            !b[..at].ends_with(|c: char| c == '.' || c == '_' || c.is_ascii_alphanumeric())
        })
    };
    for function in [
        "verify_blake3_block_compression",
        "verify_levels_with_points",
        "level1_with_points",
        "build_level_shape",
        "derive_levels_bound",
        "build_level_bound",
        "prepare_as_level_bound",
        "check_stop",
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
    use super::wlfm::ProgramRows;
    let plan = super::whir_block::words_tests::default_level_1_fixture_plan();
    let at = |index| (LevelStop::DEFAULT, index);
    let program = plan.closed_block_program().expect("level 1");
    let rows = ProgramRows::of(&program);
    let rounds = level_rounds(&plan);
    let bound = Some(*plan.id());
    let shaped = build_level_shape(&rows, rounds, at(1), DEFAULT_BLOCK_LAST, bound)
        .expect("level 1's shape");
    let level1 = build_level_bound(program, rounds, true, at(1), DEFAULT_BLOCK_LAST, bound)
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
    let shaped = build_level_shape(&rows, rounds, at(2), DEFAULT_BLOCK_LAST, bound)
        .expect("level 2's shape");
    let level2 = build_level_bound(program, rounds, true, at(2), DEFAULT_BLOCK_LAST, bound)
        .expect("level 2");
    let whole = level2.build.artifacts.without_columns();
    assert_eq!(format!("{whole:?}"), format!("{:?}", shaped.artifacts));
    assert_eq!(whole.program_id, shaped.artifacts.program_id);
}
