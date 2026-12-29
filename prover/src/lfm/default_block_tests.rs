//! The default block pipeline: [`super::levels::prove_blake3_block_compression`],
//! the CLI's published file ([`BlockLevelsFile`]) and
//! [`BlockLevelsFile::verify_compression`].
//!
//! - The format both entries name, pinned constant by constant, and the
//!   statement tag byte for byte, so a change of any constant fails a test by
//!   name.
//! - The timing harness's default format is that format.
//! - At the test posture, an honest small block is proved by the default
//!   prover, written and read as the CLI does, and accepted; every tamper of
//!   the verifier's input (the last level's values and bytes, its header, the
//!   outer file, each statement field) is refused by name.
//! - Box tier: a proof made with ONE constant changed in the prover alone is
//!   refused by the default verifier ([`MUTANTS`]).
//!
//! Every entry that installs the process format runs in a process of its own:
//! a parent test starts this binary again on one child test, under an
//! environment scrubbed of the format words ([`child`]).

use super::last_level::{LAST_FILE_HEADER, LastLevel, ProofCompression};
use super::levels::{DEFAULT_BLOCK_LAST, LevelStop};
use super::levels_file::BlockLevelsFile;
use crate::block_whir::BlockFormat;
use stark::proof::options::BaseFormat;

/// The environment words a child's environment is scrubbed of: every format
/// word of the block, its levels and the timing harness, so a box's own words
/// cannot move what a child proves or checks.
const SCRUBBED_PREFIXES: [&str; 9] = [
    "LAMBDA_VM_ZF_",
    "BLOCK_WHIR_",
    "LAMBDA_VM_B3_BASE_",
    "LAMBDA_VM_WHIR_",
    "LAMBDA_VM_LAST_LEVEL_",
    "LAMBDA_VM_LFM_",
    "LAMBDA_VM_LEVELS_",
    "LFM_WHIR_",
    "RTA_",
];

/// Run the child test `name` of this binary in a process of its own, its
/// environment scrubbed ([`SCRUBBED_PREFIXES`]) and then `env` set. Returns
/// whether it passed, and its stdout and stderr. A child that calls the
/// default prover sets [`super::levels::DEFAULT_BLOCK_CHILD_ENV`] in `env`.
pub(crate) fn child(name: &str, env: &[(&str, String)]) -> (bool, String, String) {
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("the test binary"));
    cmd.args([
        "--exact",
        name,
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]);
    for (word, _) in std::env::vars_os() {
        if let Some(word) = word.to_str()
            && SCRUBBED_PREFIXES.iter().any(|p| word.starts_with(p))
        {
            cmd.env_remove(word);
        }
    }
    for (word, value) in env {
        cmd.env(word, value);
    }
    let out = cmd.output().expect("the test binary runs");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (
        out.status.success() && stdout.contains("1 passed"),
        stdout,
        stderr,
    )
}

/// Every field of a block format by name, each as its `Debug` text: the
/// fields of the format and of its WHIR format, destructured with no rest
/// pattern, so a field added to either fails to compile here until it is
/// compared.
fn format_fields(f: &BlockFormat) -> Vec<(&'static str, String)> {
    let BlockFormat {
        zf,
        group_polys,
        b3_rounds,
        max_groups,
        prepared,
        leaf_query,
        argue,
        group,
        keccak_rnd,
        ecdas,
        page_run_log2,
    } = f;
    let crate::zf_format::ZfFormat {
        cap,
        whir_cap,
        fri,
        one_row,
        whir_folds,
        whir_stack,
        whir_grind,
        whir_grind_bits,
        whir_blowup,
        whir_leaves,
        whir_trees,
        base,
    } = zf;
    vec![
        ("zf.cap", format!("{cap:?}")),
        ("zf.whir_cap", format!("{whir_cap:?}")),
        ("zf.fri", format!("{fri:?}")),
        ("zf.one_row", format!("{one_row:?}")),
        ("zf.whir_folds", format!("{whir_folds:?}")),
        ("zf.whir_stack", format!("{whir_stack:?}")),
        ("zf.whir_grind", format!("{whir_grind:?}")),
        ("zf.whir_grind_bits", format!("{whir_grind_bits:?}")),
        ("zf.whir_blowup", format!("{whir_blowup:?}")),
        ("zf.whir_leaves", format!("{whir_leaves:?}")),
        ("zf.whir_trees", format!("{whir_trees:?}")),
        ("zf.base", format!("{base:?}")),
        ("group_polys", format!("{group_polys:?}")),
        ("b3_rounds", format!("{b3_rounds:?}")),
        ("max_groups", format!("{max_groups:?}")),
        ("prepared", format!("{prepared:?}")),
        ("leaf_query", format!("{leaf_query:?}")),
        ("argue", format!("{argue:?}")),
        ("group", format!("{group:?}")),
        ("keccak_rnd", format!("{keccak_rnd:?}")),
        ("ecdas", format!("{ecdas:?}")),
        ("page_run_log2", format!("{page_run_log2:?}")),
    ]
}

/// `a` and `b` field for field ([`format_fields`]): the first field that
/// differs, by name, or `None`.
fn first_difference(a: &BlockFormat, b: &BlockFormat) -> Option<String> {
    format_fields(a)
        .into_iter()
        .zip(format_fields(b))
        .find(|((_, x), (_, y))| x != y)
        .map(|((name, x), (_, y))| format!("{name}: {x} against {y}"))
}

/// ★ The default block's format, constant by constant: the fields of
/// [`BlockFormat::DEFAULT`] (every one named, so a new field fails to compile
/// until it is pinned here), the statement tag it gives, the BLAKE3 base's
/// constants (its cap, final polynomial and local lookups), the last level's
/// format and file, the chain's stop, the levels' rate, group size and chunk
/// cap, the statement's caps and the security target. A silent change of any
/// of them fails here by name.
#[test]
fn the_default_block_format_is_pinned_constant_by_constant() {
    let f = crate::block_whir::BlockFormat::DEFAULT;
    // Literals, so a change inside the base's constant fails here too.
    assert_eq!(
        format!("{:?}", f.zf.base),
        "BaseFormat { hash: Blake3 }",
        "the 7-round BLAKE3 base over binary trees"
    );
    let golden: [(&str, &str); 22] = [
        ("zf.cap", "Auto"),
        ("zf.whir_cap", "Auto"),
        ("zf.fri", "Dp"),
        ("zf.one_row", "Off"),
        ("zf.whir_folds", "First(FirstFold(6))"),
        ("zf.whir_stack", "StackVars(27)"),
        ("zf.whir_grind", "Query"),
        ("zf.whir_grind_bits", "18"),
        ("zf.whir_blowup", "2"),
        ("zf.whir_leaves", "Coset"),
        ("zf.whir_trees", "One"),
        ("zf.base", "BaseFormat { hash: Blake3 }"),
        ("group_polys", "4"),
        ("b3_rounds", "Whir { shrink: 3, caps_by_q: true }"),
        ("max_groups", "1024"),
        ("prepared", "true"),
        ("leaf_query", "Lean"),
        (
            "argue",
            // Route 2's draw rule (D-ROUTE2-PARITY option b): every step draws c₂.
            "Batched { bin_log_cells: 26, pack: Chunks { tree_log_cells: 22 }, ladder: DoubleC2 }",
        ),
        ("group", "Indexed"),
        ("keccak_rnd", "LeanLocal"),
        ("ecdas", "Halves"),
        ("page_run_log2", "4"),
    ];
    let fields = format_fields(&f);
    assert_eq!(fields.len(), golden.len(), "every field has a golden");
    let wrong: Vec<String> = fields
        .iter()
        .zip(golden)
        .filter_map(|((name, got), (want_name, want))| {
            assert_eq!(*name, want_name, "the goldens in field order");
            (got != want).then(|| format!("{name}: {got}, pinned {want}"))
        })
        .collect();
    assert!(wrong.is_empty(), "the default format moved: {wrong:#?}");
    assert_eq!(
        String::from_utf8(crate::block_whir::block_format_tag(&f)).expect("an ASCII tag"),
        // `/LC`: route 2's ladder, every step drawing c₂ (was `/L2`, c₂ when used).
        "LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V3/B3R7/C8/F9/G4/W3/Cq/LC/LL1/CL1",
        "the default block's statement tag"
    );
    assert!(
        f.local_lookups(),
        "KECCAK_RND's byte lookups argued per group"
    );

    // The BLAKE3 base's cap and final polynomial, constants the chains and
    // the tag read. `black_box`: the constant is what is pinned.
    assert_eq!(std::hint::black_box(crate::block_whir::B3_BASE_CAP), 8);
    assert_eq!(
        format!(
            "{:?}",
            std::hint::black_box(crate::block_whir::B3_BASE_FINAL)
        ),
        "Vars(9)"
    );
    assert!(
        std::hint::black_box(crate::block_whir::B3_BASE_LOCAL_DEFAULT),
        "local lookups on"
    );

    // The chain and its last level.
    assert_eq!(LevelStop::DEFAULT, LevelStop::Levels(2));
    assert_eq!(
        DEFAULT_BLOCK_LAST,
        LastLevel {
            evaluated: true,
            first_fold: Some(4),
            final_poly: multilinear::whir_chain::FinalPoly::Vars(9),
            ..LastLevel::OFF
        }
    );
    assert_eq!(DEFAULT_BLOCK_LAST.code(), Some(7));
    assert_eq!(super::last_level::LAST_FILE_MAGIC, *b"LVLF");
    assert_eq!(super::last_level::LAST_FILE_VERSION, 1);
    assert_eq!(LAST_FILE_HEADER, 7);
    // The published file: `LVBLOCK3`, its version, the default profile's code,
    // its last level's tight body; the profile's chain stop and last level.
    // Version 14 since level 1's page order version 2; 15 under the canonical
    // tiers and 44 under design B (a format each, refused by the other builds
    // by name).
    assert!(BlockLevelsFile::is_published(b"LVBLOCK3"));
    let version = if cfg!(feature = "designb-v3") {
        44
    } else if cfg!(feature = "canon-tiers") {
        15
    } else {
        14
    };
    assert_eq!(super::last_level::LAST_FILE_VERSION_COMPRESSION, version);
    // A tier chain's file closes with its Merkle frontiers; every other file carries paths.
    let wire = if cfg!(feature = "designb-v3") { 4 } else { 3 };
    assert_eq!(super::last_level::BLOCK_WIRE_CODE, wire);
    assert_eq!(super::last_level::TIGHT_WIRE_CODE, 3);
    assert_eq!(ProofCompression::DEFAULT, ProofCompression::One);
    assert_eq!(ProofCompression::DEFAULT.code(), 1);
    assert_eq!(ProofCompression::DEFAULT.stop(), LevelStop::DEFAULT);
    assert_eq!(
        ProofCompression::DEFAULT.last(),
        LastLevel {
            rate: super::wlfm::WlfmRate::Four,
            shrink: Some(2),
            ..DEFAULT_BLOCK_LAST
        }
    );
    // Level 1 bound by evaluation: the retired points file's versions (4,
    // and before it 3 and 2), the points' caps, the columns digest's tag and
    // its two published words (256 bits).
    assert_eq!(super::last_level::LAST_FILE_VERSION_POINTS, 4);
    assert_eq!(
        super::last_level::LAST_FILE_VERSION_POINTS_DECOMPOSED_RANGE,
        3
    );
    assert_eq!(super::last_level::LAST_FILE_VERSION_POINTS_GREEDY, 2);
    assert_eq!(super::last_level::MAX_FILE_POINTS, 4096);
    assert_eq!(super::last_level::MAX_POINT_COORDINATES, 64);
    assert_eq!(
        super::wlfm::DIGESTED_COLUMNS_TAG,
        b"LAMBDAVM_LFM_DIGESTED_COLUMNS_V1/B3W"
    );
    // Its heads: 76 bytes, then 20 a table (the height four bytes).
    assert_eq!(super::wlfm::digested_columns_head(&[0; 32], 0).len(), 76);
    assert_eq!(super::wlfm::DIGESTED_TABLE_HEAD, 20);
    assert_eq!(super::wlfm_leg::DIGEST_PUBLIC_WORDS, 2);
    // The lean BLAKE3 tables' cut: chunks of at most 2^19 rows (2^22 for the
    // one-output selects and the cap tables), at least 2^3, and a family's
    // tail under 2^12 rows folded into one padded chunk.
    assert_eq!(super::b3l_tables::TAIL_LOG, 12);
    assert_eq!(super::b3l_tables::CHUNK_LOG, 19);
    assert_eq!(super::b3l_tables::MUX_CHUNK_LOG, 22);
    assert_eq!(super::b3l_tables::MIN_CHUNK_LOG, 3);
    assert_eq!(format!("{:?}", super::levels::LEVEL_RATE), "Two");
    assert_eq!(super::wlfm::WLFM_GROUP_POLYS, 4);
    assert_eq!(super::wlfm::WLFM_CHUNK_LOG, 22);

    // What a statement may state.
    assert_eq!(crate::block_whir::BLOCK_MAX_GROUPS, 1024);
    assert_eq!(crate::block_whir::BLOCK_MAX_TABLES, 1 << 16);
    assert_eq!(crate::block_whir::BLOCK_MAX_TABLE_VARS, 27);

    // The security target, and at production the base chain's round-0
    // queries and grind at its tallest stack.
    let (target, queries) = if cfg!(feature = "security-160") {
        (160, 294)
    } else {
        (128, 229)
    };
    assert_eq!(crate::multilinear_prove::CHAIN_SECURITY_BITS, target);
    if !crate::security_posture::TEST_POSTURE {
        let config = f.chain_config(&[(1, 27)]);
        assert_eq!((config.num_queries, config.grind.query), (queries, 18));
    }

    // The levels' own chain, by name: every level's levers and the last
    // level's, as levers.
    let levers = [
        format!("{:?}", super::levels::level_levers()),
        format!("{:?}", DEFAULT_BLOCK_LAST.levers()),
    ];
    println!("DEFAULT LEVERS PIN: {levers:?}");
    // At production, the three chains of the default block at a 2^27 stack
    // (the base's, level 1's, the last level's under the base's round form):
    // each one's fold word, every round's query count, its grind and its cap.
    if !crate::security_posture::TEST_POSTURE && !cfg!(feature = "security-160") {
        let shapes = [(1usize, 27usize)];
        let rounds = Some(3u8);
        let level = |levers: &super::wlfm::WlfmLevers| {
            super::wlfm::wlfm_config_levers(super::levels::LEVEL_RATE, levers, rounds, &shapes)
                .expect("a level's chain config")
        };
        let chains = [
            ("base", f.chain_config(&shapes)),
            ("level 1", level(&super::levels::level_levers())),
            ("last level", level(&DEFAULT_BLOCK_LAST.levers())),
        ];
        let got: Vec<String> = chains
            .iter()
            .map(|(name, c)| {
                format!(
                    "{name}: fold word {:#x} · queries {:?} · grind {:?} · cap {:?}",
                    c.fold_word(),
                    c.round_queries(27),
                    c.grind,
                    c.format.cap
                )
            })
            .collect();
        println!("DEFAULT CHAINS PIN: {got:#?}");
        assert_eq!(
            got, CHAINS_AT_27,
            "the default block's three chains at 2^27"
        );
    }
    assert_eq!(levers[0], LEVEL_LEVERS, "every level's levers");
    assert_eq!(levers[1], LAST_LEVEL_LEVERS, "the last level's levers");
    // What the default block proves under its binding: level 1 digested, the
    // last level's identity bound to the block (the chain configs are the
    // ones above: a config reads no binding).
    let bound = |index, is_last| {
        format!(
            "{:?}",
            super::levels::levers_bound(
                DEFAULT_BLOCK_LAST,
                super::levels::ChainKind::Bound([0; 32]),
                index,
                is_last,
            )
        )
    };
    assert_eq!(bound(1, false), LEVEL_1_BOUND_LEVERS, "level 1's levers");
    assert_eq!(
        bound(2, true),
        LAST_LEVEL_BOUND_LEVERS,
        "the last level's levers"
    );
}

/// [`super::levels::level_levers`] under BLAKE3, as `Debug` prints it.
// `cuts`: route 2's keyed per-family cuts lever (S2); none on an unbound level.
const LEVEL_LEVERS: &str = "WlfmLevers { prep: Stacked, final_poly: Off, fold: None, first_fold: None, shrink: None, argue_bin: None, grind: None, cuts: ChipCuts {}, witness_mult: false }";

/// Level 1's levers under the default block's binding, as `Debug` prints them.
// `witness_mult`: design B1, level 1's send counts are witness columns (`SOUNDNESS.md` section 8).
// `cuts`: route 2's keyed cuts, level 1's base ALU (chip 1) at 2^20 (S2), its extension ALU
// (chip 2) at 2^20 (T2 slice 1: clears the 2^22 + 2^21 cliff of the tuple program's XALU), its
// lanes (chip 5) at 2^20 and split remainders (kinds pricing: the bank's two remainder cliffs).
const LEVEL_1_BOUND_LEVERS: &str = "WlfmLevers { prep: Digested, final_poly: Off, fold: None, \
     first_fold: None, shrink: None, argue_bin: None, grind: None, cuts: ChipCuts {1: 20, 2: 20, 5: 20} + split remainders, witness_mult: true }";

/// The last level's levers under the default block's binding.
// `cuts`: route 2's keyed cut, level 2's extension ALU (chip 2) at 2^19 (S2).
// `witness_mult`: design B, every level of today's chain (`SOUNDNESS.md` section 8).
const LAST_LEVEL_BOUND_LEVERS: &str = "WlfmLevers { prep: EvaluatedBound, final_poly: Vars(9), \
     fold: None, first_fold: Some(4), shrink: None, argue_bin: None, grind: None, cuts: ChipCuts {2: 19}, witness_mult: true }";

/// [`DEFAULT_BLOCK_LAST`]'s levers under BLAKE3, as `Debug` prints them.
// `cuts`: none on an unbound level (S2's lever).
const LAST_LEVEL_LEVERS: &str = "WlfmLevers { prep: Evaluated, final_poly: Vars(9), fold: None, \
     first_fold: Some(4), shrink: None, argue_bin: None, grind: None, cuts: ChipCuts {}, witness_mult: false }";

/// At production, the base's, level 1's and the last level's chain configs at
/// a 2^27 stack: fold word, per-round query counts, grind and cap.
const CHAINS_AT_27: [&str; 3] = [
    "base: fold word 0x8041fb9180070006 · queries [229, 57, 46, 39, 33, 29, 26] · grind \
     GrindBits { folding: 0, ood: 0, query: 18 } · cap Fixed(8)",
    "level 1: fold word 0x8041eb0180070006 · queries [229, 57, 46, 39, 33, 29, 26] · grind \
     GrindBits { folding: 0, ood: 0, query: 18 } · cap Auto",
    "last level: fold word 0x8000fb9180070004 · queries [229, 114, 76, 57, 46, 39, 33] · grind \
     GrindBits { folding: 0, ood: 0, query: 18 } · cap Auto",
];

/// The CLI's prover and verifier name one format: both default entries take
/// [`BlockFormat::DEFAULT`], the last level's format and encoding the file
/// carries are the constants pinned above, and the CLI writes and reads its
/// file through [`BlockLevelsFile`] alone. Read from the source.
#[test]
fn the_default_entries_and_the_cli_name_one_format() {
    let levels = include_str!("levels.rs");
    let body = |src: &str, name: &str| -> String {
        let at = src
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("defines {name}"));
        let rest = &src[at..];
        let end = rest.find("\n}\n").expect("a body's end");
        rest[..end].split_whitespace().collect::<Vec<_>>().join(" ")
    };
    for (entry, calls) in [
        (
            "verify_blake3_block_compression_using",
            &[
                "let format = crate::block_whir::BlockFormat::DEFAULT;",
                "let last = compression.last();",
                "compression.stop(),",
                "CapMux::Packed",
            ][..],
        ),
        (
            "prove_blake3_block_compression",
            &[
                "let format = crate::block_whir::BlockFormat::DEFAULT;",
                "compression.stop(),",
                "compression.last(),",
            ][..],
        ),
    ] {
        let b = body(levels, entry);
        for call in calls {
            assert!(b.contains(call), "{entry} must contain `{call}`");
        }
    }
    let file = include_str!("levels_file.rs");
    assert!(
        body(file, "of_compression").contains("last_level: compression_file(run, compression)?"),
        "the file holds the profile's last level in the tight encoding"
    );
    let cli = include_str!("../../../bin/cli/src/main.rs");
    // Both prove commands (one block, a series) prove and write through
    // one step, which holds the calls.
    for entry in ["cmd_prove_block_levels", "cmd_prove_block_series"] {
        assert!(
            body(cli, entry).contains("prove_block_to("),
            "{entry} must prove through prove_block_to"
        );
    }
    let prove = body(cli, "prove_block_to");
    for call in [
        "prove_blake3_block_compression(elf, input, level, stream_wrap)",
        "BlockLevelsFile::of_compression(&run, level)?",
        "file.to_published_bytes(level)?",
    ] {
        assert!(prove.contains(call), "prove must contain `{call}`");
    }
    let parse = body(cli, "parse_block_proof");
    for call in [
        "BlockLevelsFile::from_published(bytes, expected)?",
        "BlockLevelsFile::from_range_published(bytes, expected)?",
    ] {
        assert!(parse.contains(call), "parse must contain `{call}`");
    }
    let verify = body(cli, "cmd_verify_block_levels");
    for call in [
        "parse_block_proof(&bytes, expected)?",
        "key.verify_ethrex(&elf, &file, level, range, chain_config_hash)",
        "file.verify_range_compression_ethrex(&elf, level, chain_config_hash)",
        "file.verify_compression_ethrex(&elf, level, chain_config_hash)",
    ] {
        assert!(verify.contains(call), "verify must contain `{call}`");
    }
}

/// The default prover refuses, by name, to run in the shared test process
/// (it would install the process format under every other test): a test
/// calls it in a process of its own ([`child`]), which carries
/// [`super::levels::DEFAULT_BLOCK_CHILD_ENV`]. Nothing is proved.
#[test]
fn the_default_prover_refuses_the_shared_test_process() {
    if std::env::var_os(super::levels::DEFAULT_BLOCK_CHILD_ENV).is_some() {
        println!("a child process: the guard does not apply");
        return;
    }
    let refused =
        super::levels::prove_blake3_block_compression(&[], &[], ProofCompression::DEFAULT, true)
            .err()
            .expect("refused in the shared test process");
    assert!(
        refused.contains("requires a test subprocess")
            && refused.contains(super::levels::DEFAULT_BLOCK_CHILD_ENV),
        "{refused}"
    );
}

/// ★ A panic in the default verifier's derivation (a frame check, an
/// emitter, a column build: the work done on the claimed statement before
/// any proof byte) is a refusal naming it, not a crash: with the test hook
/// that panics at the plan's start, the entry returns an `Err` saying the
/// derivation panicked; without it, the same input is refused by the frame
/// and nothing panics. Nothing is proved.
#[test]
fn a_panic_in_the_default_verifiers_derivation_is_a_refusal() {
    use super::levels::{DERIVATION_PANICS_FOR_TEST, verify_blake3_block_compression};
    // A version-9 header and one empty group-point set, so the file's reader
    // does not refuse before the derivation.
    let level = ProofCompression::DEFAULT;
    let mut file = super::last_level::LAST_FILE_MAGIC.to_vec();
    file.extend_from_slice(&[
        super::last_level::LAST_FILE_VERSION_COMPRESSION,
        level.code(),
        super::last_level::BLOCK_WIRE_CODE,
    ]);
    super::last_level::put_group_point_sets(&mut file, &[Vec::new()]).expect("one empty set");
    let counts = crate::TableCounts {
        cpu: 0,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 0,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 0,
        keccak_rnd: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    };
    let statement = crate::block_whir::OwnedBlockStatement {
        table_num_vars: Vec::new(),
        runtime_page_ranges: Vec::new(),
        table_counts: counts,
        public_output: Vec::new(),
        num_private_input_pages: 0,
        groups: Vec::new(),
        fused_memory: [0, 0],
        word_memory: [0; 7],
        call_tables: Vec::new(),
        split: None,
    };
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    DERIVATION_PANICS_FOR_TEST.with(|c| c.set(true));
    let panicked = verify_blake3_block_compression(&elf, statement.view(), &file, level);
    DERIVATION_PANICS_FOR_TEST.with(|c| c.set(false));
    let refused = panicked.expect_err("a panicking derivation is refused");
    assert!(
        refused.contains("the verifier's derivation panicked on this statement")
            && refused.contains("a test's derivation panic"),
        "{refused}"
    );
    let framed = verify_blake3_block_compression(&elf, statement.view(), &file, level)
        .expect_err("an empty statement is refused");
    assert!(
        !framed.contains("panicked"),
        "the frame's refusal: {framed}"
    );
}

/// The timing harness's BLAKE3 setup (`rta_a_real_block_through_its_levels`):
/// the environment's WHIR format moved onto the BLAKE3 levels' base and
/// installed as the process format, the tree's configuration read for the
/// levels, and each group's runs opened as one chain. Installs the process
/// format: a test calling it runs in a process of its own.
pub(super) fn rta_blake3_config() -> super::block_settings::BlockSettings {
    use crate::zf_format::ZfFormat;
    let zf =
        super::levels::blake3_levels_zf(ZfFormat::from_env().expect("the environment's format"));
    zf.check_leaves().expect("leaves");
    zf.check_trees().expect("trees");
    ZfFormat::install(zf).expect("install the format");
    let mut cfg = super::block_settings::BlockSettings::from_env_for_levels()
        .unwrap_or_else(|e| panic!("{e}"));
    cfg.format.group = multilinear::whir_chain::GroupFold::Indexed;
    assert_eq!(cfg.format.zf.base, BaseFormat::B3_WHIR);
    cfg
}

/// ★ The timing harness proves the CLI's format: in a process with no format
/// word set, the harness's BLAKE3 format ([`rta_blake3_config`]) is
/// [`BlockFormat::DEFAULT`] field for field, under the same base options,
/// last level, cap check and share form the default prover requires. So a
/// harness timing and a `prove` run prove the same bytes' format, and
/// the two cannot drift apart silently.
#[test]
fn the_timing_harness_proves_the_default_format() {
    let (ok, stdout, stderr) = child(
        "lfm::default_block_tests::the_timing_harness_format_in_its_own_process",
        &[("DEFAULT_BLOCK_CHILD", "harness".to_string())],
    );
    assert!(ok, "the harness's format child:\n{stdout}\n{stderr}");
}

/// Run by [`the_timing_harness_proves_the_default_format`].
#[test]
#[ignore = "run in a process of its own by the_timing_harness_proves_the_default_format"]
fn the_timing_harness_format_in_its_own_process() {
    assert_eq!(
        std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
        Ok("harness"),
        "run by its parent"
    );
    let cfg = rta_blake3_config();
    let cli = crate::block_whir::BlockFormat::DEFAULT;
    assert_eq!(
        first_difference(&cfg.format, &cli),
        None,
        "the harness's format and the CLI's"
    );
    assert_eq!(
        crate::block_whir::block_format_tag(&cfg.format),
        crate::block_whir::block_format_tag(&cli)
    );
    assert_eq!(
        format!("{:?}", super::proof::block_base_options()),
        format!("{:?}", super::proof::block_base_options_under(&cli.zf)),
        "the harness's base options and the CLI's"
    );
    assert_eq!(super::last_level::last_level(), Ok(DEFAULT_BLOCK_LAST));
}

/// What a verification of a changed input said: accepted, or refused with
/// its text.
fn verdict(r: Result<(), String>) -> String {
    match r {
        Ok(()) => "ACCEPTED".to_string(),
        Err(e) => format!("REFUSED: {e}"),
    }
}

/// `file` with its statement changed by `edit`.
#[cfg(feature = "test-security")]
fn with_statement(
    file: &BlockLevelsFile,
    edit: impl FnOnce(&mut crate::block_whir::OwnedBlockStatement),
) -> BlockLevelsFile {
    let mut file = file.clone();
    edit(&mut file.statement);
    file
}

/// `file` with its last level's bytes changed by `edit`.
#[cfg(feature = "test-security")]
fn with_last_level(file: &BlockLevelsFile, edit: impl FnOnce(&mut Vec<u8>)) -> BlockLevelsFile {
    let mut file = file.clone();
    edit(&mut file.last_level);
    file
}

/// The ELF the default block's accept test proves: a small block whose
/// statement has an output to tamper (four committed bytes).
const ACCEPT_GUEST: &str = "test_commit_4";

/// ★ The default entries accept their own file, and refuse every tamper of
/// the verifier's input by name. At the test posture, in a process of its
/// own (the default prover installs the process format): a small block
/// proved by [`super::levels::prove_blake3_block_compression`] at the
/// default profile, published as `prove` writes it and read as `verify`
/// reads it ([`BlockLevelsFile::from_published`]), is accepted by
/// [`BlockLevelsFile::verify_compression`]; then, sharing that one proof:
/// - one value of the last proof changed (a state word's lane, a root's
///   byte, a commit-time answer) and the proof re-encoded; one byte of its
///   tight body flipped, a trailing byte, the body cut;
/// - the inner header: its magic, versions 0 to 4 and 0x83, another
///   profile's code and an unknown one, every other wire code, every
///   truncation;
/// - level 1's group point (this block's level 1 is one group): its first
///   and last coordinates changed, the point left out, a second added, a
///   coordinate added or dropped, a coordinate at the modulus, the set count
///   and the point count above their caps, no set, two sets, the points cut
///   short;
/// - each statement field: an output byte, a height, a count, the two groups
///   swapped and two tables of a group out of height order (route-2
///   admission, by name), two equal-height tables of a group swapped, a group
///   cut in two, the private input's page count, a
///   page range, a word count, a non-zero fused pair, 1,025 groups, and
///   hostile shapes;
/// - another ELF, and a statement and a last level swapped between two
///   blocks;
/// - the published bytes: the outer magic, its version, its profile code
///   (against the inner one, unknown, and against the reader's expected
///   one), a byte cut, a trailing byte, sixteen bytes before the file.
///
/// Each refusal's text is asserted, so a change that makes the entry refuse
/// everything, or refuse at another check, fails here.
#[cfg(feature = "test-security")]
#[test]
fn the_default_block_entry_accepts_its_own_file_and_refuses_every_tamper() {
    let (ok, stdout, stderr) = child(
        "lfm::default_block_tests::the_default_block_entry_in_its_own_process",
        &[("DEFAULT_BLOCK_CHILD", "accept".to_string())],
    );
    for line in stdout.lines() {
        if let Some(at) = line.find("DEFAULT BLOCK") {
            println!("{}", &line[at..]);
        }
    }
    assert!(ok, "the default block's child:\n{stdout}\n{stderr}");
}

/// ★ A full check that failed with a prove given up does not refuse the next prove of the process
/// ([`super::designb_host::forget_v3_checks`]): a prove whose level 1 is refused after its program
/// was made, its check failing too, then an honest one; then one whose early program is not used
/// and whose check fails. Both honest files are, byte for byte, the one proved first. Run it alone,
/// with `DEFAULT_BLOCK_CHILD=1`, `LAMBDA_VM_DETERMINISTIC_GRIND=1`, `LAMBDA_VM_FIXED_TRACE_HASH=1`,
/// the release macros in `LAMBDA_DESIGNB_MACROS` and the tier file of compression 4 in
/// `LAMBDA_DESIGNB_TIERS`. Not at the test posture, whose chain has no tier file.
#[cfg(all(
    feature = "designb-v3",
    not(any(feature = "test-security", feature = "blake2b-320"))
))]
#[test]
#[ignore = "proves a small block five times in a process of its own; needs release files"]
fn a_failed_check_left_by_a_prove_given_up_does_not_refuse_the_next() {
    use super::designb_host::sched2::items::FAIL_NEXT_CHECK;
    use super::levels::{ALWAYS_EARLY_PROGRAM_FOR_TEST, set_level1_program_fault_for_test};
    use crate::block_whir::{EarlyFault, set_early_fault_for_test};
    use std::sync::atomic::Ordering::SeqCst;
    let level = ProofCompression::Four;
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    let prove = || {
        super::levels::prove_blake3_block_compression(&elf, &[], level, true)
            .and_then(|run| BlockLevelsFile::of_compression(&run, level))
            .and_then(|file| file.to_published_bytes(level))
    };
    let honest = prove().expect("an honest prove");

    set_level1_program_fault_for_test(true);
    FAIL_NEXT_CHECK.store(true, SeqCst);
    let refused = prove().expect_err("an inadmissible level 1 is refused");
    set_level1_program_fault_for_test(false);
    assert!(refused.contains("not admissible"), "{refused}");
    assert!(!FAIL_NEXT_CHECK.load(SeqCst), "its check had begun");
    let next = prove().expect("the next prove joins its own check alone");
    assert!(next == honest, "the next prove's file");

    let unused = super::levels::early_mismatches();
    ALWAYS_EARLY_PROGRAM_FOR_TEST.store(true, SeqCst);
    set_early_fault_for_test(EarlyFault::PublicOutput);
    FAIL_NEXT_CHECK.store(true, SeqCst);
    let next = prove().expect("the final program's check alone is joined");
    set_early_fault_for_test(EarlyFault::None);
    ALWAYS_EARLY_PROGRAM_FOR_TEST.store(false, SeqCst);
    assert_eq!(super::levels::early_mismatches(), unused + 1);
    assert!(next == honest, "the file made from the final statement");

    // A prove's own failed check still refuses it.
    FAIL_NEXT_CHECK.store(true, SeqCst);
    let refused = prove().expect_err("its own check failed");
    assert!(refused.contains("failed by a test"), "{refused}");
}

/// Run by [`the_default_block_entry_accepts_its_own_file_and_refuses_every_tamper`].
#[cfg(feature = "test-security")]
#[test]
#[ignore = "run in a process of its own by the_default_block_entry_accepts_its_own_file_and_refuses_every_tamper"]
fn the_default_block_entry_in_its_own_process() {
    use super::last_level::{encode_wrap, put_group_point_sets, take_group_point_sets};
    use super::verifier_key::VerifierKey;
    use super::verify_stamps::record_with_census;
    use super::whir_block::{KEEP_ROOTS_FOR_TEST, kept_roots_for_test};
    use crate::tables::decode::{KEEP_DECODE_FOR_TEST, kept_decodes_for_test};
    use crate::tables::types::{FE, FEE};
    assert_eq!(
        std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
        Ok("accept"),
        "run by its parent"
    );
    let level = ProofCompression::DEFAULT;
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    let run = super::levels::prove_blake3_block_compression(&elf, &[], level, true)
        .unwrap_or_else(|e| panic!("the default prover proves {ACCEPT_GUEST}: {e}"));
    let bytes = BlockLevelsFile::of_compression(&run, level)
        .and_then(|f| f.to_published_bytes(level))
        .expect("the CLI's file");
    let (read, file) =
        BlockLevelsFile::from_published(&bytes, None).expect("the CLI reads its own file");
    assert_eq!(read, level, "the file names its profile");
    file.verify_compression(&elf, level)
        .expect("the default verifier accepts the honest file");
    assert_eq!(
        file.statement.public_output, run.base_proof.public_output,
        "the file claims the block's output"
    );
    super::verifier_key::check_default_proof(&elf, &file, level, &run.base_proof.public_output);
    println!(
        "DEFAULT BLOCK ACCEPTED: {} bytes · {} groups · {} tables · last level {} bytes",
        bytes.len(),
        file.statement.groups.len(),
        file.statement.table_num_vars.len(),
        file.last_level.len()
    );
    // The prover's line for level 1's points and its own checks of them.
    if let Some(points) = &run.times.level1_points {
        println!("DEFAULT BLOCK {}", points.line());
    }
    // Each level's program as the prover took it: its instructions and its
    // lean BLAKE3 compressions.
    println!(
        "DEFAULT BLOCK LEVEL SIZES: {}",
        run.times
            .sizes
            .iter()
            .enumerate()
            .map(|(i, (instrs, b3l))| format!(
                "level {} {instrs} instructions {b3l} lean compressions",
                i + 1
            ))
            .collect::<Vec<_>>()
            .join(" · ")
    );

    // A second honest block, for the swaps between two blocks.
    let other_elf = crate::test_utils::asm_elf_bytes(SECOND_GUEST);
    let other = super::levels::prove_blake3_block_compression(&other_elf, &[], level, true)
        .and_then(|run| BlockLevelsFile::of_compression(&run, level))
        .unwrap_or_else(|e| panic!("the default prover proves {SECOND_GUEST}: {e}"));
    other
        .verify_compression(&other_elf, level)
        .expect("the default verifier accepts the second block");

    // Exercise both resident caches with a key that has no prepared stacks.
    KEEP_DECODE_FOR_TEST.with(|c| c.set(true));
    KEEP_ROOTS_FOR_TEST.with(|c| c.set(true));
    let empty_key = VerifierKey::new(&elf);
    for kept in [0, 1] {
        let (verdict, _, census) =
            record_with_census(|| empty_key.verify(&elf, &file, level, false));
        assert_eq!(
            verdict.expect("the empty key falls back"),
            run.base_proof.public_output.as_slice()
        );
        assert!(
            census.contains(&format!(
                "plan prepared stacks: 1 ({kept} kept by the process, 0 from the verifier key)"
            )),
            "{census:?}"
        );
        assert_eq!(kept_decodes_for_test(), 1);
        assert_eq!(kept_roots_for_test(), 1);
    }
    let refused = file
        .verify_compression(&other_elf, level)
        .expect_err("the other ELF cannot use the cached program and roots");
    assert!(refused.contains("its prepared columns are"), "{refused}");
    assert_eq!(kept_decodes_for_test(), 2);
    assert_eq!(kept_roots_for_test(), 1);
    KEEP_ROOTS_FOR_TEST.with(|c| c.set(false));
    KEEP_DECODE_FOR_TEST.with(|c| c.set(false));

    // The last level's parts: its header, level 1's group points (profile 1
    // carries one set), the tight final proof.
    let after_header = &file.last_level[LAST_FILE_HEADER..];
    let (sets, tight) = take_group_point_sets(after_header, 1, super::levels::MAX_LEVELS - 1)
        .expect("the honest points");
    assert_eq!(
        sets.len(),
        1,
        "profile 1 carries level 1's group points alone"
    );
    let points = sets[0].clone();
    let points_len = after_header.len() - tight.len();
    let body = tight.len();
    let prefix = LAST_FILE_HEADER + points_len;
    // The final proof re-encoded as the prover encodes it: the block's words
    // and the digests are the verifier's (derived), the state words carried.
    let proof = run.proofs.last().expect("a last proof").clone();
    let artifacts = &run.levels.last().expect("a last level").build.artifacts;
    let top = run.plan.top_layout().total();
    let digests: Vec<super::LfmWord> = proof.public_words[top..].iter().map(|(_, w)| *w).collect();
    let (_, state) = super::whir_block::tight_public_words(&run.plan, &digests);
    let with_body = |tight: Vec<u8>| -> BlockLevelsFile {
        let mut last_level = file.last_level[..prefix].to_vec();
        last_level.extend_from_slice(&tight);
        BlockLevelsFile {
            last_level,
            ..file.clone()
        }
    };
    let reencoded = |edit: &dyn Fn(&mut super::wlfm::WlfmProof)| -> BlockLevelsFile {
        let mut p = proof.clone();
        edit(&mut p);
        with_body(encode_wrap(&run.plan, artifacts, &p, &digests).expect("re-encode"))
    };
    assert_eq!(
        reencoded(&|_| {}).last_level,
        file.last_level,
        "the honest proof re-encodes to its own bytes"
    );
    let repointed = |edit: &dyn Fn(&mut Vec<Vec<FEE>>)| -> BlockLevelsFile {
        let mut q = points.clone();
        edit(&mut q);
        let mut last_level = file.last_level[..LAST_FILE_HEADER].to_vec();
        put_group_point_sets(&mut last_level, &[q]).expect("the points re-encoded");
        last_level.extend_from_slice(tight);
        BlockLevelsFile {
            last_level,
            ..file.clone()
        }
    };
    // Each row: what changed, the verdict, and the one text that names the
    // check that owns it (or ACCEPTED).
    let v = |f: &BlockLevelsFile| verdict(f.verify_compression(&elf, level));
    // The reader names its own version, which `the_default_block_format_is_pinned_…` pins.
    let own = super::last_level::LAST_FILE_VERSION_COMPRESSION;
    let other_version =
        [0, 1, 2, 3, 4].map(|v| format!("LVLF version {v}, expected version {own}"));
    // D14: the two route-2 tampers below are admitted by the host entry and
    // not governed, by the statement rules' check named.
    {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = super::proof::block_base_options_under(&format.zf);
        for (name, edit, want) in [
            (
                "the two groups swapped",
                (|s: &mut crate::block_whir::OwnedBlockStatement| s.groups.swap(0, 1))
                    as fn(&mut crate::block_whir::OwnedBlockStatement),
                "not in canonical order",
            ),
            (
                "a group's first two tables swapped",
                |s: &mut crate::block_whir::OwnedBlockStatement| s.groups[0].swap(0, 1),
                "not in canonical (height-descending) order",
            ),
        ] {
            let m = with_statement(&file, edit).statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(m.view(), &elf, &opts, &format)
                    .unwrap_or_else(|e| panic!("{name}: admitted: {e:?}"));
            // The small guest's output is not the entry's 192 bytes (rule 2): the pin off on
            // this thread so governance reaches the statement rules.
            super::whir_block::R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(true));
            let g = super::whir_block::r2_governs_in(&frame, &m.view(), &format).err();
            super::whir_block::R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
            let g = g.unwrap_or_else(|| panic!("{name}: not governed"));
            assert!(
                g.starts_with(super::whir_block::R2_GOV_RULES[3]) && g.contains(want),
                "{name}: {g}"
            );
            println!("R2GOV tamper {name}: admitted, not governed: {g}");
        }
    }
    // Level 1 of this block is one group: the file states one point, every
    // table of the group takes a prefix of it in the verifier's own table
    // order (`wlfm::expand_group_points`), so there is no order of points
    // in the file to swap, reverse or repeat.
    assert_eq!(points.len(), 1, "level 1 is one group");
    let height = points[0].len();
    println!("DEFAULT BLOCK POINTS: 1 group point · {height} coordinates");
    // The first coordinate's bytes: the set count, the point count, the
    // first point's height and its prefix reference (no prefix), each a
    // one-byte varint here.
    assert!(height < 128, "one-byte varints");
    let first_coordinate = LAST_FILE_HEADER + 4;
    let mut cases: Vec<(&str, String, &str)> = vec![
        // The proof's values.
        (
            "a state word's lane",
            v(&reencoded(&|p| {
                use math::field::traits::IsPrimeField;
                let lane = &mut p.public_words[state.start].1[0];
                let value = crate::tables::types::GoldilocksField::canonical(lane.value());
                *lane = FE::from(value ^ 1);
            })),
            DOES_NOT_VERIFY,
        ),
        (
            "a root's byte",
            v(&reencoded(&|p| p.proof.roots[0][0] ^= 1)),
            DOES_NOT_VERIFY,
        ),
        (
            "a commit-time answer",
            v(&reencoded(&|p| p.commit_ood[0] += FEE::one())),
            DOES_NOT_VERIFY,
        ),
        (
            "the body's middle byte flipped",
            v(&with_last_level(&file, |b| b[prefix + body / 2] ^= 0x10)),
            LAST_LEVEL,
        ),
        (
            "the body's last byte flipped",
            v(&with_last_level(&file, |b| {
                let at = b.len() - 1;
                b[at] ^= 0x10
            })),
            LAST_LEVEL,
        ),
        (
            "a trailing byte after the tight body",
            v(&with_last_level(&file, |b| b.push(0))),
            "1 trailing bytes",
        ),
        (
            "the body cut in half",
            v(&with_last_level(&file, |b| b.truncate(prefix + body / 2))),
            TRUNCATED,
        ),
        // The inner header.
        (
            "the header's magic",
            v(&with_last_level(&file, |b| b[0] ^= 1)),
            "missing LVLF compression header",
        ),
        (
            "version 0",
            v(&with_last_level(&file, |b| b[4] = 0)),
            &other_version[0],
        ),
        (
            "version 1",
            v(&with_last_level(&file, |b| b[4] = 1)),
            &other_version[1],
        ),
        (
            "version 2",
            v(&with_last_level(&file, |b| b[4] = 2)),
            &other_version[2],
        ),
        (
            "version 3",
            v(&with_last_level(&file, |b| b[4] = 3)),
            &other_version[3],
        ),
        (
            "version 4",
            v(&with_last_level(&file, |b| b[4] = 4)),
            &other_version[4],
        ),
        (
            "version 0x83",
            v(&with_last_level(&file, |b| b[4] = 0x83)),
            "block proof version 0x83: a proof of an earlier format version",
        ),
        (
            "profile 2's code",
            v(&with_last_level(&file, |b| b[5] = 2)),
            "LVLF compression level 2, expected 1",
        ),
        (
            "an unknown profile code",
            v(&with_last_level(&file, |b| b[5] = 9)),
            "unknown proof compression level 9",
        ),
    ];
    for (wire, refusal) in [
        (0u8, "LVLF wire code 0, expected tight (3)"),
        (1, "LVLF wire code 1, expected tight (3)"),
        (2, "LVLF wire code 2, expected tight (3)"),
        (4, "LVLF wire code 4, expected tight (3)"),
    ] {
        cases.push((
            "another wire code",
            v(&with_last_level(&file, |b| b[6] = wire)),
            refusal,
        ));
    }
    for cut in 0..LAST_FILE_HEADER {
        cases.push((
            "the header truncated",
            v(&with_last_level(&file, |b| b.truncate(cut))),
            "truncated LVLF compression header",
        ));
    }
    // Level 1's group points, each refused by the check that owns it: the
    // points' reader (bytes), the expansion's shape test (count, height:
    // before anything is evaluated), or the last proof, whose public input
    // the digest of level 1's columns at the points is (a value moved).
    cases.extend([
        (
            "a point's coordinate changed",
            v(&repointed(&|q| q[0][0] += FEE::one())),
            DOES_NOT_VERIFY,
        ),
        (
            "the point's last coordinate changed",
            v(&repointed(&|q| {
                let last = q[0].len() - 1;
                q[0][last] += FEE::one()
            })),
            DOES_NOT_VERIFY,
        ),
        (
            "a point left out",
            v(&repointed(&|q| {
                q.pop();
            })),
            GROUP_COUNT_DIFFERS,
        ),
        (
            "a point added",
            v(&repointed(&|q| q.push(q[0].clone()))),
            GROUP_COUNT_DIFFERS,
        ),
        (
            "a coordinate added",
            v(&repointed(&|q| q[0].push(FEE::one()))),
            GROUP_HEIGHT_DIFFERS,
        ),
        (
            "a coordinate dropped",
            v(&repointed(&|q| {
                q[0].pop();
            })),
            GROUP_HEIGHT_DIFFERS,
        ),
        (
            "a coordinate at the modulus",
            v(&with_last_level(&file, |b| {
                b[first_coordinate..first_coordinate + 8]
                    .copy_from_slice(&0xFFFF_FFFF_0000_0001u64.to_le_bytes());
            })),
            "at or above the modulus",
        ),
        (
            "a set count above the cap",
            v(&with_last_level(&file, |b| {
                b[LAST_FILE_HEADER] = super::levels::MAX_LEVELS as u8
            })),
            "a length of 8, past the limit 7",
        ),
        (
            "a point count above the cap",
            v(&with_last_level(&file, |b| {
                b[LAST_FILE_HEADER + 1] = 0x81;
                b.insert(LAST_FILE_HEADER + 2, 0x20);
            })),
            "a length of 4097, past the limit 4096",
        ),
        (
            "no point set",
            v(&with_last_level(&file, |b| b[LAST_FILE_HEADER] = 0)),
            "file carries 0 group-point sets, expected at least 1",
        ),
        (
            "a second point set",
            v(&{
                let mut last_level = file.last_level[..LAST_FILE_HEADER].to_vec();
                put_group_point_sets(&mut last_level, &[points.clone(), points.clone()])
                    .expect("two sets");
                last_level.extend_from_slice(tight);
                BlockLevelsFile {
                    last_level,
                    ..file.clone()
                }
            }),
            "the chain has 1 digested levels, file carries 2",
        ),
        (
            "the points cut short",
            v(&with_last_level(&file, |b| {
                b.truncate(first_coordinate + 24)
            })),
            "the encoding ends at byte",
        ),
    ]);
    // Each statement field. Group 0 holds at least two tables and the block
    // states a page range, so every row below runs. Under route-2 admission a
    // test-sized block is two groups at the default format: its tables, then
    // the page group (class P, exactly one, last), so the two can be swapped.
    assert!(
        file.statement.groups[0].len() >= 2,
        "group 0 holds two tables"
    );
    assert!(
        !file.statement.runtime_page_ranges.is_empty(),
        "the block states a page range"
    );
    assert_eq!(
        file.statement.groups.len(),
        if crate::block_whir::ROUTE2_SLOT_GROUPS {
            2
        } else {
            1
        },
        "route 2 states the page group apart: the tables' group, then P"
    );
    println!(
        "DEFAULT BLOCK GROUPS: {:?}",
        file.statement
            .groups
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>()
    );
    let tables = file.statement.table_num_vars.len() as u32;
    // Two adjacent members of group 0 at one height: a swap route-2
    // admission cannot see (its order is height-descending only).
    let equal_heights = {
        let (g, h) = (&file.statement.groups[0], &file.statement.table_num_vars);
        (0..g.len() - 1)
            .find(|&i| h[g[i] as usize] == h[g[i + 1] as usize] && g[i] != g[i + 1])
            .map(|i| (i, i + 1))
            .expect("group 0 holds two tables at one height")
    };
    cases.extend([
        // The output moves the block's id, so level 1's identity and the
        // last proof's public words: the last proof refuses it.
        (
            "an output byte",
            v(&with_statement(&file, |s| s.public_output[0] ^= 1)),
            DOES_NOT_VERIFY,
        ),
        (
            "a height",
            v(&with_statement(&file, |s| s.table_num_vars[0] += 1)),
            "states 2^21 rows — its table is 2^20 rows",
        ),
        (
            "a table count",
            v(&with_statement(&file, |s| s.table_counts.cpu += 1)),
            "the statement implies 13 tables and states 12 heights",
        ),
        (
            "the private input's page count",
            v(&with_statement(&file, |s| s.num_private_input_pages += 1)),
            "the statement implies 13 tables and states 12 heights",
        ),
        (
            "a word count",
            v(&with_statement(&file, |s| s.word_memory[0] += 1)),
            "the statement implies 13 tables and states 12 heights",
        ),
        (
            "a non-zero fused pair",
            v(&with_statement(&file, |s| s.fused_memory = [1, 0])),
            "the word memory format states no fused table, not [1, 0]",
        ),
        (
            "1,025 groups",
            v(&with_statement(&file, |s| s.groups = vec![vec![0]; 1025])),
            "1025 groups — a block takes at most 1024",
        ),
        (
            "a page range",
            v(&with_statement(&file, |s| {
                s.runtime_page_ranges[0].count += 1
            })),
            "MalformedPageLayout",
        ),
        // D14 (review R-ROUTE2-GOV M1): route-2 admission refuses nothing. A
        // swap of the two groups (classes out of order) and a group's first
        // two tables swapped (out of height order) are ADMITTED, NOT GOVERNED
        // by the statement rules (checked by name below: today's leaf with
        // straight ladders on the branch's base format), and refused after
        // the statement step: the levels the verifier derives are not the
        // proof's.
        (
            "the two groups swapped",
            v(&with_statement(&file, |s| s.groups.swap(0, 1))),
            NOT_GOVERNED_REFUSED,
        ),
        (
            "a group's first two tables swapped",
            v(&with_statement(&file, |s| s.groups[0].swap(0, 1))),
            NOT_GOVERNED_REFUSED,
        ),
        // A partition admission accepts still moves level 1's program, so its
        // columns (the last proof) or its group point's shape (here its
        // group's tallest table).
        (
            "two equal-height tables of a group swapped",
            v(&with_statement(&file, |s| {
                let (a, b) = equal_heights;
                s.groups[0].swap(a, b)
            })),
            DOES_NOT_VERIFY,
        ),
        (
            "a group cut in two",
            v(&with_statement(&file, |s| {
                let group = s.groups.remove(0);
                let (a, b) = group.split_at(group.len() / 2);
                s.groups.insert(0, b.to_vec());
                s.groups.insert(0, a.to_vec());
            })),
            GROUP_HEIGHT_DIFFERS,
        ),
        // Hostile statement shapes: refused, and none panics the verifier.
        (
            "no groups",
            v(&with_statement(&file, |s| s.groups.clear())),
            "the groups cover 0 of 12 tables",
        ),
        (
            "an empty group",
            v(&with_statement(&file, |s| s.groups.push(Vec::new()))),
            "an empty group",
        ),
        (
            "a table index past the end",
            v(&with_statement(&file, |s| s.groups[0].push(tables))),
            "group names table 12 of 12",
        ),
        (
            "a table in two groups",
            v(&with_statement(&file, |s| {
                let t = s.groups[0][0];
                s.groups.push(vec![t])
            })),
            "is in two groups",
        ),
        (
            "a height of 28",
            v(&with_statement(&file, |s| {
                let last = s.table_num_vars.len() - 1;
                s.table_num_vars[last] = 28
            })),
            "is over 28 variables; the round form's counts are charged a stack of 27 at most",
        ),
        (
            "a count of u32::MAX",
            v(&with_statement(&file, |s| {
                s.table_counts.cpu = u32::MAX as usize
            })),
            "the statement's counts imply 4294967304 tables besides its pages",
        ),
        // The public claim is the ELF: another program's ELF, and a
        // statement and a last level swapped between two blocks (the last
        // proof read under the other block's shape: its tight decoder).
        (
            "another ELF",
            verdict(file.verify_compression(&other_elf, level)),
            "its prepared columns are",
        ),
        (
            "this statement with the other block's last level",
            v(&BlockLevelsFile {
                last_level: other.last_level.clone(),
                ..file.clone()
            }),
            LAST_LEVEL,
        ),
        (
            "the other block's statement with this last level",
            verdict(
                BlockLevelsFile {
                    last_level: file.last_level.clone(),
                    ..other.clone()
                }
                .verify_compression(&other_elf, level),
            ),
            LAST_LEVEL,
        ),
    ]);
    // The published bytes, read as `verify` reads them (its profile from the
    // header unless the caller names one).
    let published =
        |b: &[u8], expected: Option<ProofCompression>| match BlockLevelsFile::from_published(
            b, expected,
        ) {
            Ok((level, f)) => verdict(f.verify_compression(&elf, level)),
            Err(e) => format!("REFUSED: {e}"),
        };
    let with_bytes = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut b = bytes.clone();
        edit(&mut b);
        b
    };
    cases.extend([
        (
            "the outer magic",
            published(&with_bytes(&|b| b[7] ^= 1), None),
            "missing LVBLOCK3 header",
        ),
        (
            "the outer version 4",
            published(&with_bytes(&|b| b[8] = 4), None),
            Box::leak(
                format!(
                    "block proof version 0x4, expected {:#x}",
                    super::last_level::LAST_FILE_VERSION_COMPRESSION
                )
                .into_boxed_str(),
            ),
        ),
        (
            "the outer version 0x83",
            published(&with_bytes(&|b| b[8] = 0x83), None),
            "block proof version 0x83: a proof of an earlier format version; verify it with the release that made it",
        ),
        (
            "the outer profile 2 over the inner profile 1",
            published(&with_bytes(&|b| b[9] = 2), None),
            "LVLF compression level 1, expected 2",
        ),
        (
            "an unknown outer profile",
            published(&with_bytes(&|b| b[9] = 9), None),
            "unknown proof compression level 9",
        ),
        (
            "profile 2 expected by the reader",
            published(&bytes, Some(ProofCompression::Two)),
            "block proof compression level 1, expected 2",
        ),
        (
            "the published file cut by a byte",
            published(&bytes[..bytes.len() - 1], None),
            TRUNCATED,
        ),
        (
            "a byte after the published file",
            published(&with_bytes(&|b| b.push(0)), None),
            "1 trailing bytes",
        ),
        (
            "sixteen bytes before the published file",
            published(&[&[0u8; 16][..], &bytes[..]].concat(), None),
            "missing LVBLOCK3 header",
        ),
    ]);
    let mut wrong = Vec::new();
    for (what, got, expected) in &cases {
        println!("DEFAULT BLOCK TAMPER {what}: {got}");
        let matched = if *expected == "ACCEPTED" {
            got == "ACCEPTED"
        } else if *expected == TRUNCATED {
            // Where the cut falls is on the proof's bytes, which move with
            // the guest's build: inside a field (the bytes end) or right
            // after a length that claims more elements than bytes are left
            // (refused as a length past the limit the bytes left allow).
            got.starts_with("REFUSED")
                && (got.contains("the encoding ends at byte")
                    || (got.contains(" elements in ") && got.contains(" bytes"))
                    || (got.contains("a length of ") && got.contains(", past the limit ")))
        } else if *expected == NOT_GOVERNED_REFUSED {
            // Past the statement step (admitted, not governed), refused by a
            // later check.
            got.starts_with("REFUSED")
                && !got.contains("route 2 refuses")
                && !got.contains("statement:")
        } else if *expected == LAST_LEVEL {
            // A raw byte of the tight body: what it is (a value, a sibling, a
            // length, a reference into the dedup table, a presence bit) falls
            // on the proof's bytes, which move with the program and with the
            // grind's nonces. Its owner is the last proof's own reading: the
            // decoder or the last proof's check, after the statement's frame
            // and level 1's points.
            got.starts_with("REFUSED")
                && !got.contains("statement:")
                && !got.contains(GROUP_COUNT_DIFFERS)
                && !got.contains(GROUP_HEIGHT_DIFFERS)
        } else {
            got.starts_with("REFUSED") && got.contains(expected)
        };
        if !matched {
            wrong.push(format!("{what}: {got} (expected {expected:?})"));
        }
        assert!(
            !got.contains("panicked"),
            "{what}: the verifier's derivation panicked: {got}"
        );
    }
    assert!(
        wrong.is_empty(),
        "tampers not refused as pinned: {wrong:#?}"
    );
}

/// A tamper row's owner when one raw byte of the last level's tight body is
/// changed, or the body is another block's: the last proof's own reading,
/// its decoder or its check, whichever the byte's field meets.
#[cfg(feature = "test-security")]
const LAST_LEVEL: &str = "the last level's decoder or its check";

/// A tamper row's owner when the last level's body is cut short: the
/// decoder's refusal of a body that ends early, by any of its texts (the
/// bytes end inside a field, or a length claims more elements than bytes
/// are left: past the limit the bytes left allow), whichever the cut meets
/// first.
#[cfg(feature = "test-security")]
const TRUNCATED: &str = "the decoder, at a body cut short";

/// The second block the accept test proves, for the swaps between two
/// blocks.
#[cfg(feature = "test-security")]
const SECOND_GUEST: &str = "basic_program";

/// D14: a statement route 2's rules refuse is admitted and not governed, then
/// refused past the statement step (the derived levels are not the proof's).
#[cfg(feature = "test-security")]
const NOT_GOVERNED_REFUSED: &str = "admitted, not governed, refused later";

// ======================= one constant moved by the prover ===================

/// What the default verifier must say: the refusal's text holds one of these.
const DOES_NOT_VERIFY: &str = "the last level does not verify";

/// The published file's group points against level 1's groups: their count
/// (`wlfm::expand_group_points`).
const GROUP_COUNT_DIFFERS: &str = "group points, expected";

/// The published file's group points against level 1's groups: a point's
/// length against its group's tallest table (`wlfm::expand_group_points`).
const GROUP_HEIGHT_DIFFERS: &str = "coordinates, expected";

/// The last proof's check refusing at the host's evaluation of the last
/// level's own instruction columns (`check_preprocessed`).
const LAST_COLUMNS_DIFFER: &str = "a proof made in another is refused): PreprocessedMismatch";

/// The prover's file writer refusing a last level the tight encoding cannot
/// state (`wire::TightShape::of`): the published file carries the evaluated
/// round form alone.
const NOT_TIGHT: &str = "tight proof encoding needs the evaluated BLAKE3 round form";

/// The statement's own check of its table count against its heights, with
/// no count named (they are the guest's).
const STATEMENT_COUNTS_DIFFER: &str = "InvalidTableCounts(\"the statement implies ";

/// What a prover moves off the default block: its format, the chain's stop,
/// the last level's format (the file names the default profile, whose last
/// level the verifier takes), and the levels' rate.
#[derive(Clone, Copy)]
struct Change {
    format: BlockFormat,
    stop: LevelStop,
    last: LastLevel,
    level_rate_four: bool,
    /// A level's program forged (1 or 2): its first zero-divisor assertion
    /// made a multiply (`levels::test_hooks::forge_level`), its shape
    /// unchanged.
    forge_level: Option<usize>,
    /// The prover's leg digesting level 1's columns under a test's fault
    /// (`wlfm_leg::faults::set_digest`); the prover's digest self-check is
    /// left out under it, so its file reaches the verifier.
    digest_fault: super::wlfm_leg::faults::DigestFault,
    /// One cell of the prover's own level-1 columns changed before it checks
    /// level 1's claims against them (`levels::test_hooks::fault_level1_columns`).
    fault_level1_columns: bool,
    /// The lean tables' tail rule cut at another log than the format's
    /// (`b3l_tables::TAIL_LOG`) in the prover alone (0: the greedy cut before
    /// the rule), `b3l_tables::test_tail`.
    tail_log: Option<u32>,
    /// The last level's version byte written in place of the published
    /// file's (`None`: version 9, which the child asserts).
    file_version: Option<u8>,
    /// The BLAKE3 base's cap height and final polynomial moved in the prover
    /// alone (`block_whir::test_base`; `None`: the format's constants).
    base_cap: Option<u8>,
    base_final: Option<multilinear::whir_chain::FinalPoly>,
}

impl Change {
    fn none() -> Self {
        Self {
            format: crate::block_whir::BlockFormat::DEFAULT,
            stop: ProofCompression::DEFAULT.stop(),
            last: ProofCompression::DEFAULT.last(),
            level_rate_four: false,
            forge_level: None,
            digest_fault: super::wlfm_leg::faults::DigestFault::None,
            fault_level1_columns: false,
            tail_log: None,
            file_version: None,
            base_cap: None,
            base_final: None,
        }
    }
}

/// The line a digest-control row's child prints: its own last proof
/// verified under the public words it publishes.
const DIGEST_CONTROL: &str = "DIGEST CONTROL";

/// The digest control: the run's last proof verified under its own public
/// words, the digests its prover published (what the verifier would accept
/// with its derivation of the digests left out), printed as
/// `DIGEST CONTROL accepted` or `DIGEST CONTROL refused: ...`.
fn digest_control(run: &super::levels::LevelsRun) -> String {
    let (Some(level), Some(proof)) = (run.levels.last(), run.proofs.last()) else {
        return format!("{DIGEST_CONTROL} refused: no last level");
    };
    match super::wlfm::verify_wlfm(&level.build.artifacts, proof, &proof.public_words) {
        Ok(()) => format!("{DIGEST_CONTROL} accepted"),
        Err(e) => format!("{DIGEST_CONTROL} refused: {e}"),
    }
}

/// The line a tail mutant's child prints with the levels its cut moves.
const TAIL_MOVES: &str = "LEAN TAIL MOVES";

/// Each level's lean families whose cut moves from the format's tail rule
/// (`b3l_tables::TAIL_LOG`) to the rule at `t`, read off the level programs'
/// own row counts, each family printed: `(level from 1, family)`. Under the
/// greedy cut (`t = 0`) a family moves when its rows under 2^12 are two or
/// more greedy pieces; at 11 when its rows mod 2^12 are in 2,049..=4,095
/// (two tables in place of one); at 13 when its rows mod 2^13 are in
/// 4,097..=8,191 (one in place of two). Empty: the mutant's file is honest.
fn lean_tail_moves(run: &super::levels::LevelsRun, t: u32) -> Vec<(usize, &'static str)> {
    use super::b3l_tables::{LeanFamily, MIN_CHUNK_LOG, TAIL_LOG};
    use super::blake3_lean::{ROUNDS, chunk_rows_tail};
    let mut moves = Vec::new();
    for (k, level) in run.levels.iter().enumerate() {
        let g = &level.program.groups;
        let n = g.b3l.real_rows;
        if n == 0 {
            continue;
        }
        for (family, name, rows) in [
            (LeanFamily::Rounds, "rounds", ROUNDS * n),
            (LeanFamily::Heads, "heads", n),
            (LeanFamily::Muxes, "muxes", g.mux.real_rows),
            (LeanFamily::Caps, "caps", g.cap.real_rows),
            (LeanFamily::CapReads, "cap reads", g.cap_read.real_rows),
        ] {
            // Both cuts at explicit logs: in this process `B3lShape::cut`
            // takes the mutant's.
            let cap = family.chunk_log();
            let format = chunk_rows_tail(rows, cap, MIN_CHUNK_LOG, TAIL_LOG);
            let moved = chunk_rows_tail(rows, cap, MIN_CHUNK_LOG, t);
            println!(
                "LEAN TAIL {t}: level {} {name}: {rows} rows ({} mod 2^12, {} mod 2^13), {} \
                 tables at {TAIL_LOG}, {} at {t}",
                k + 1,
                rows % (1 << 12),
                rows % (1 << 13),
                format.len(),
                moved.len()
            );
            if format != moved {
                moves.push((k + 1, name));
            }
        }
    }
    moves
}

/// What this build's reader says of a file under version 2.
const OLD_VERSION_2: &str = match super::last_level::LAST_FILE_VERSION_COMPRESSION {
    14 => "LVLF version 2, expected version 14",
    15 => "LVLF version 2, expected version 15",
    32 => "LVLF version 2, expected version 32",
    44 => "LVLF version 2, expected version 44",
    36 => "LVLF version 2, expected version 36",
    46 => "LVLF version 2, expected version 46",
    _ => panic!("a new file version: say here what its reader answers"),
};

/// What the default verifier must do with a mutant's file.
#[derive(Clone, Copy, Debug)]
enum Expect {
    /// Refused, its text holding one of these.
    Refused(&'static [&'static str]),
    /// Accepted: the constant is inert at this format, for the reason given
    /// (a named survivor).
    Inert(&'static str),
    /// Refused at production as the first expectation says; inert at the
    /// test posture, for the reason given.
    RefusedAtProduction(&'static Expect, &'static str),
    /// Not a proof the prover makes, or not one the published file can
    /// state: the prover or its file writer refuses the change, its text
    /// holding one of these (the constant cannot move alone).
    ProverRefuses(&'static [&'static str]),
    /// Refused by the last proof's own reading: its tight decoder (a proof
    /// of another shape than the verifier's last level: a level below moved
    /// its shape) or its check, after the statement's frame, the file's
    /// header and level 1's points passed.
    RefusedByTheLastProof,
    /// Refused after the statement's frame and the file's header: by level
    /// 1's group points' shape (their count, a point's length) or by the
    /// last proof's reading. For a row on a guest whose trace moves with its
    /// build (its bytes depend on the directory it was compiled in): the
    /// same constant then moves level 1's group shape on one build, or only
    /// its columns or a later level's shape on another, so the row pins the
    /// checks, not one comparison.
    RefusedByLevel1OrTheLastProof,
    /// A tail row: refused by the owner of the levels its child measured
    /// moving (`TAIL_MOVES`): level 1 moving,
    /// [`Expect::RefusedByLevel1OrTheLastProof`]; level 2 alone, the last
    /// proof's reading. No measured line: never matched.
    RefusedByTheMovedLevels,
    /// Refused as "the last level does not verify" while its child's own
    /// last proof verifies under the digests it publishes
    /// ([`digest_control`]): only the digest the verifier derives from its
    /// own level columns refuses the file (the range path's control). RED
    /// target: the derived digests the tight arm of
    /// `levels::verify_levels_with_points` hands `tight_public_words`.
    RefusedByTheDerivedDigest,
}

/// A guest's private input.
#[derive(Clone, Copy, Debug)]
enum Input {
    None,
    /// Two pages and 300 bytes (`page_runs` reads both pages).
    TwoPages,
    /// Thirty-two whole pages: one run of private-input pages, aligned to 32
    /// pages where the input is mapped, so 16-page and 32-page runs cut it
    /// differently.
    ThirtyTwoPages,
}

impl Input {
    fn bytes(self) -> Vec<u8> {
        match self {
            Input::None => Vec::new(),
            Input::TwoPages => (0..(crate::tables::page::DEFAULT_PAGE_SIZE as u32 + 300))
                .map(|i| (i * 7 + 3) as u8)
                .collect(),
            Input::ThirtyTwoPages => (0..(32 * crate::tables::page::DEFAULT_PAGE_SIZE as u32))
                .map(|i| (i * 7 + 3) as u8)
                .collect(),
        }
    }
}

/// One prover-side change of the default block: its name, the class of
/// constant it moves (`row`, as [`MUTANTS`] numbers them; 0 for a control or
/// a survivor), the guest it
/// proves, the environment its prover's process runs under, the change, and
/// the expected verdict.
struct Mutant {
    name: &'static str,
    row: u8,
    guest: &'static str,
    input: Input,
    env: &'static [(&'static str, &'static str)],
    change: fn(&mut Change),
    expect: Expect,
}

/// A guest big enough for the argue's packing and bins to bind: a CPU table
/// of 2^20 rows.
const BIG_GUEST: &str = "fib_iterative_1M";

/// A guest whose CPU table is 2^21 rows, the block's cut: big enough for the
/// default packing price of 22 to cut a table.
const HUGE_GUEST: &str = "fib_iterative_2M";

/// The argue's trees one a table.
fn pack_off(c: &mut Change) {
    if let multilinear::whir_chain::ArgueFormat::Batched { pack, .. } = &mut c.format.argue {
        *pack = multilinear::whir_chain::GkrPack::Off;
    }
}

/// The argue's trees cut where a cut saves more than 2^21 cells.
fn pack_21(c: &mut Change) {
    if let multilinear::whir_chain::ArgueFormat::Batched { pack, .. } = &mut c.format.argue {
        *pack = multilinear::whir_chain::GkrPack::Chunks { tree_log_cells: 21 };
    }
}

/// The argue's bins of 2^25 cells.
fn bins_25(c: &mut Change) {
    if let multilinear::whir_chain::ArgueFormat::Batched { bin_log_cells, .. } = &mut c.format.argue
    {
        *bin_log_cells = 25;
    }
}

/// ★ The prover-side changes, one constant each, and the controls (no change,
/// accepted) for each guest. Survivors are named with why they are inert,
/// and a change the prover itself refuses (a constant that cannot move
/// alone) is named with its refusal.
/// Rows: 1 memory and registers (no mutant: one format each is left), 2 round form, 3 blowup, 4 leaf order and
/// round-0 trees, 5 fold schedule, 6 stack cap, 7 grind, 8 the BLAKE3 base's
/// cap and final polynomial (constants, moved in the prover alone), 9 group
/// size, 10 the argue's ladder, packing and bins, 11 KECCAK_RND's form, 12
/// ECDAS's form, 13 page runs, 14 leaf query, share form and cap check, 15
/// chain stop, 16 the last level's levers, 17 the levels' rate, 18 the WHIR
/// format's STARK fields and the prepared tables, 19 level 1's binding (a
/// level forged, the leg's digest faulted, or the prover's own level-1
/// columns), 20 the lean tables' tail rule.
const MUTANTS: &[Mutant] = &[
    Mutant {
        name: "control",
        row: 0,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |_| {},
        expect: Expect::Inert("no change: the honest proof"),
    },
    Mutant {
        name: "rounds-fri",
        row: 2,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.b3_rounds = crate::block_whir::B3Rounds::WHIR3,
        expect: Expect::ProverRefuses(&["an explicit shrink requires the WHIR round form"]),
    },
    Mutant {
        name: "rounds-caps-by-base",
        row: 2,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.b3_rounds = crate::block_whir::B3Rounds::Whir {
                shrink: 3,
                caps_by_q: false,
            }
        },
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "rounds-shrink-2",
        row: 2,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.b3_rounds = crate::block_whir::B3Rounds::Whir {
                shrink: 2,
                caps_by_q: true,
            }
        },
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "blowup-4",
        row: 3,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_blowup = 4,
        expect: Expect::RefusedByTheLastProof,
    },
    // A base format whose level 1 keeps the honest shape (leaf order, round-0
    // trees, the base's cap, the group size): its columns move, so their
    // digest, the last proof's public input, and the last proof refuses it.
    Mutant {
        name: "leaves-natural",
        row: 4,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.zf.whir_leaves = crate::zf_format::LeafOrder::Natural;
            c.format.zf.whir_trees = crate::zf_format::Round0Trees::Each;
        },
        expect: Expect::Refused(&[DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "trees-each",
        row: 4,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_trees = crate::zf_format::Round0Trees::Each,
        expect: Expect::Refused(&[DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "first-fold-5",
        row: 5,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.zf.whir_folds = multilinear::whir_chain::WhirFolds::First(
                multilinear::whir_chain::FirstFold::new(5).expect("a fold of 5"),
            )
        },
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "folds-uniform",
        row: 5,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_folds = multilinear::whir_chain::WhirFolds::Uniform,
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "stack-26",
        row: 6,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.zf.whir_stack =
                multilinear::whir_chain::StackVars::new(26).expect("a stack of 26")
        },
        expect: Expect::Inert(
            "every group of this block fits one polynomial under either cap, so its layout and \
             its proof are the same; where a group needs more than one, the verifier lays it out \
             under its own cap of 27 and refuses the proof (stack-22-1m)",
        ),
    },
    Mutant {
        name: "grind-all",
        row: 7,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_grind = crate::zf_format::WhirGrind::All,
        expect: Expect::Refused(&[DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "grind-bits-20",
        row: 7,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_grind_bits = 20,
        // At production a 20-bit grind moves level 1's tables: level 1's
        // group points or the last proof's reading refuses it.
        expect: Expect::RefusedAtProduction(
            &Expect::RefusedByLevel1OrTheLastProof,
            "the test posture grinds at most 8 bits whatever the format says, so 18 and 20 \
             give one chain",
        ),
    },
    // The BLAKE3 base's cap height and final polynomial, constants of the
    // format the chains and the statement tag read, moved in the prover
    // alone: level 1's program verifies another base, so the digest the
    // verifier derives from its own level-1 columns refuses the file. RED
    // target: `BlockFormat::chain_config`'s cap and final polynomial and the
    // statement tag's `/C` and `/F` words (block_whir/format.rs), read from
    // the constants on the verifier's side.
    Mutant {
        name: "base-cap-7",
        row: 8,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.base_cap = Some(7),
        expect: Expect::Refused(&[DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "base-final-off",
        row: 8,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.base_final = Some(multilinear::whir_chain::FinalPoly::Off),
        expect: Expect::Refused(&[DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "group-3",
        row: 9,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.group_polys = 3,
        expect: Expect::Refused(&[DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "ladder-single",
        row: 10,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.argue = c
                .format
                .argue
                .with_ladder(multilinear::whir_chain::GkrLadder::Single)
        },
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "pack-off",
        row: 10,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: pack_off,
        expect: Expect::Inert(
            "this block's tables are too small for any to be cut into chunk trees at either \
             price (pack-21-1m moves the cut on a bigger block)",
        ),
    },
    Mutant {
        name: "pack-21",
        row: 10,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: pack_21,
        expect: Expect::Inert(
            "this block's tables are too small for any to be cut into chunk trees at either \
             price (pack-21-1m moves the cut on a bigger block)",
        ),
    },
    Mutant {
        name: "bins-25",
        row: 10,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: bins_25,
        expect: Expect::Inert(
            "this block's trees fit one bin of 2^25 cells (bins-25-1m splits them on a bigger \
             block)",
        ),
    },
    Mutant {
        name: "control-fib-1m",
        row: 0,
        guest: BIG_GUEST,
        input: Input::None,
        env: &[],
        change: |_| {},
        expect: Expect::Inert("no change: the honest proof"),
    },
    Mutant {
        name: "pack-off-1m",
        row: 10,
        guest: BIG_GUEST,
        input: Input::None,
        env: &[],
        change: pack_off,
        expect: Expect::Inert(
            "at the default price of 22 no table of this block is cut either (a cut saves under \
             2^22 cells), so off and 22 give one layout; pack-21-1m moves the cut and is refused",
        ),
    },
    Mutant {
        name: "pack-21-1m",
        row: 10,
        guest: BIG_GUEST,
        input: Input::None,
        env: &[],
        change: pack_21,
        expect: Expect::RefusedByLevel1OrTheLastProof,
    },
    Mutant {
        name: "bins-25-1m",
        row: 10,
        guest: BIG_GUEST,
        input: Input::None,
        env: &[],
        change: bins_25,
        expect: Expect::RefusedByLevel1OrTheLastProof,
    },
    Mutant {
        name: "control-keccak256",
        row: 0,
        guest: "test_keccak256",
        input: Input::None,
        env: &[],
        change: |_| {},
        expect: Expect::Inert("no change: the honest proof"),
    },
    Mutant {
        name: "keccak-rnd-global",
        row: 11,
        guest: "test_keccak256",
        input: Input::None,
        env: &[],
        change: |c| c.format.keccak_rnd = crate::tables::keccak_rnd::KeccakRndForm::Lean,
        expect: Expect::Refused(&[DOES_NOT_VERIFY, "LOCAL", "local"]),
    },
    Mutant {
        name: "control-ecrec",
        row: 0,
        guest: "test_ecrec",
        input: Input::None,
        env: &[],
        change: |_| {},
        expect: Expect::Inert("no change: the honest proof"),
    },
    Mutant {
        name: "ecdas-bytes",
        row: 12,
        guest: "test_ecrec",
        input: Input::None,
        env: &[],
        change: |c| c.format.ecdas = crate::tables::ecdas::EcdasForm::Bytes,
        expect: Expect::RefusedByLevel1OrTheLastProof,
    },
    Mutant {
        name: "control-page-runs",
        row: 0,
        guest: "page_runs",
        input: Input::TwoPages,
        env: &[],
        change: |_| {},
        expect: Expect::Inert("no change: the honest proof"),
    },
    Mutant {
        name: "page-run-0",
        row: 13,
        guest: "page_runs",
        input: Input::TwoPages,
        env: &[],
        change: |c| c.format.page_run_log2 = 0,
        expect: Expect::Refused(&["page", "PAGE", DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "page-run-1",
        row: 13,
        guest: "page_runs",
        input: Input::TwoPages,
        env: &[],
        change: |c| c.format.page_run_log2 = 1,
        expect: Expect::Refused(&["page", "PAGE", DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "page-run-5",
        row: 13,
        guest: "page_runs",
        input: Input::TwoPages,
        env: &[],
        change: |c| c.format.page_run_log2 = 5,
        expect: Expect::Inert(
            "this guest's runs (6 pages from page 64, 4 from page 81, two private pages) cut \
             into the same aligned blocks at 16 and 32 pages",
        ),
    },
    Mutant {
        name: "leaf-query-v1",
        row: 14,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.leaf_query = super::whir_chain::LeafQuery::V1,
        expect: Expect::Inert(
            "the lean check differs from v1 outside the round form only \
             (`ChainShape::tail_round`): the default base's chains take the round form",
        ),
    },
    Mutant {
        name: "stop-1",
        row: 15,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.stop = LevelStop::Levels(1),
        expect: Expect::ProverRefuses(&["level 1 bound by evaluation needs"]),
    },
    Mutant {
        name: "stop-too-deep",
        row: 15,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.stop = LevelStop::Levels(super::levels::MAX_LEVELS + 1),
        expect: Expect::ProverRefuses(&["level 1 bound by evaluation needs"]),
    },
    Mutant {
        name: "last-off",
        row: 16,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.last = LastLevel::OFF,
        expect: Expect::ProverRefuses(&[NOT_TIGHT]),
    },
    Mutant {
        name: "last-evaluated-only",
        row: 16,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.last = LastLevel {
                evaluated: true,
                ..LastLevel::OFF
            }
        },
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "last-first-fold-only",
        row: 16,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.last = LastLevel {
                first_fold: DEFAULT_BLOCK_LAST.first_fold,
                ..LastLevel::OFF
            }
        },
        expect: Expect::ProverRefuses(&[NOT_TIGHT]),
    },
    Mutant {
        name: "last-final-only",
        row: 16,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.last = LastLevel {
                final_poly: DEFAULT_BLOCK_LAST.final_poly,
                ..LastLevel::OFF
            }
        },
        expect: Expect::ProverRefuses(&[NOT_TIGHT]),
    },
    Mutant {
        name: "last-evaluated-off",
        row: 16,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.last.evaluated = false,
        expect: Expect::ProverRefuses(&["has not been proved end to end"]),
    },
    // The last level at another rate or shrink than the profile's: the file
    // names profile 1, whose last level the verifier takes.
    Mutant {
        name: "last-rate-2-unshrunk",
        row: 16,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.last = DEFAULT_BLOCK_LAST,
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "last-rate-8",
        row: 16,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.last.rate = super::wlfm::WlfmRate::Eight,
        expect: Expect::RefusedByTheLastProof,
    },
    Mutant {
        name: "level-rate-4",
        row: 17,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.level_rate_four = true,
        expect: Expect::ProverRefuses(&["the round form is taken at blowup 2"]),
    },
    Mutant {
        name: "stack-22-1m",
        row: 6,
        guest: BIG_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.zf.whir_stack =
                multilinear::whir_chain::StackVars::new(22).expect("a stack of 22")
        },
        expect: Expect::RefusedByLevel1OrTheLastProof,
    },
    Mutant {
        name: "group-per-poly",
        row: 9,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.group = multilinear::whir_chain::GroupFold::PerPoly,
        expect: Expect::Refused(&[DOES_NOT_VERIFY]),
    },
    Mutant {
        name: "zf-cap-off",
        row: 18,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.cap = stark::proof::options::CapPolicy::Off,
        expect: Expect::Inert(
            "the univariate STARK trees' cap: the default block proves no STARK proof (a WHIR \
             base and W-LFM levels)",
        ),
    },
    Mutant {
        name: "zf-whir-cap-off",
        row: 18,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_cap = stark::proof::options::CapPolicy::Off,
        expect: Expect::Inert(
            "the BLAKE3 base's chains take the base's own cap (`BlockFormat::chain_config` sets \
             it over this field) and the levels build their chains from their own constants",
        ),
    },
    Mutant {
        name: "zf-fri-pair",
        row: 18,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.fri = stark::proof::options::FriMode::Pair,
        expect: Expect::Inert(
            "the univariate STARK proofs' FRI folds: the default block proves no STARK proof",
        ),
    },
    Mutant {
        name: "zf-one-row-on",
        row: 18,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.one_row = stark::proof::options::OneRowMode::On,
        expect: Expect::Inert(
            "the univariate STARK proofs' one-row openings: the default block proves no STARK proof",
        ),
    },
    Mutant {
        name: "prepared-off",
        row: 18,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.prepared = false,
        expect: Expect::ProverRefuses(&["the block's recursion needs the prepared openings"]),
    },
    Mutant {
        name: "argue-per-table",
        row: 10,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.argue = multilinear::whir_chain::ArgueFormat::PerTable,
        // The base prover's refusal, or the leaf plan's (whichever the driver
        // reaches first).
        expect: Expect::ProverRefuses(&["ArgueFormatMismatch", "ArgueFormat::PerTable is refused"]),
    },
    Mutant {
        name: "control-fib-2m",
        row: 0,
        guest: HUGE_GUEST,
        input: Input::None,
        env: &[],
        change: |_| {},
        expect: Expect::Inert("no change: the honest proof"),
    },
    Mutant {
        name: "pack-off-2m",
        row: 10,
        guest: HUGE_GUEST,
        input: Input::None,
        env: &[],
        change: pack_off,
        expect: Expect::RefusedByLevel1OrTheLastProof,
    },
    Mutant {
        name: "control-page-runs-32",
        row: 0,
        guest: "page_runs",
        input: Input::ThirtyTwoPages,
        env: &[],
        change: |_| {},
        expect: Expect::Inert("no change: the honest proof"),
    },
    Mutant {
        name: "page-run-5-32",
        row: 13,
        guest: "page_runs",
        input: Input::ThirtyTwoPages,
        env: &[],
        change: |c| c.format.page_run_log2 = 5,
        // The statement's table count against its heights, whatever the
        // counts: they are the guest's pages, which move with its build.
        expect: Expect::Refused(&[STATEMENT_COUNTS_DIFFER]),
    },
    Mutant {
        name: "level1-forged",
        row: 19,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.forge_level = Some(1),
        expect: Expect::RefusedByTheDerivedDigest,
    },
    // Level 2 (the last level, bound to the block: its identity holds no
    // column) with one assertion made a multiply: the columns digest is the
    // honest one, and the host's evaluation of level 2's own columns in the
    // last proof's check refuses it.
    Mutant {
        name: "level2-forged",
        row: 19,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.forge_level = Some(2),
        expect: Expect::Refused(&[LAST_COLUMNS_DIFFER]),
    },
    // The lean tables cut by another tail rule in the prover: the greedy cut
    // before the rule (0), and the rule one log under the format's and one
    // and two over, each file in today's version (5), so only its cut
    // differs. The child measures, from the level programs' own row counts,
    // the levels whose cut moves (each family printed) and refuses to hand
    // over a vacuous row (no level moves: an honest file); the owner follows
    // from them (`Expect::RefusedByTheMovedLevels`), so no row depends on
    // the counts of one build of the guest.
    Mutant {
        name: "lean-tail-greedy",
        row: 20,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.tail_log = Some(0),
        expect: Expect::RefusedByTheMovedLevels,
    },
    Mutant {
        name: "lean-tail-11",
        row: 20,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.tail_log = Some(11),
        expect: Expect::RefusedByTheMovedLevels,
    },
    Mutant {
        name: "lean-tail-13",
        row: 20,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.tail_log = Some(13),
        expect: Expect::RefusedByTheMovedLevels,
    },
    Mutant {
        name: "lean-tail-14",
        row: 20,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.tail_log = Some(14),
        expect: Expect::RefusedByTheMovedLevels,
    },
    // The greedy cut's file under a retired last-level version (2): refused
    // by its version before anything is derived.
    Mutant {
        name: "lean-tail-version-2",
        row: 20,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.tail_log = Some(0);
            c.file_version = Some(2);
        },
        expect: Expect::Refused(&[OLD_VERSION_2]),
    },
    // One cell of the prover's own level-1 columns changed after level 1's
    // prove (its columns and its trace's prefix disagree, as under a fill
    // fault): the prover's check of level 1's claims against its own columns
    // refuses beside level 2, and no file is written.
    Mutant {
        name: "level1-columns-fault",
        row: 19,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.fault_level1_columns = true,
        expect: Expect::ProverRefuses(&["the proof's trace is not its program's"]),
    },
    // The prover's leg leaving the second table's last column out of its
    // digest: its last proof publishes another digest than the one the
    // verifier derives, so the last proof refuses it.
    Mutant {
        name: "leg-omits-a-column",
        row: 19,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.digest_fault = super::wlfm_leg::faults::DigestFault::OmitColumn(1),
        expect: Expect::RefusedByTheDerivedDigest,
    },
];

/// ★ Box tier: a proof made with ONE constant of the default block changed in
/// the prover alone is refused by the default verifier, with the refusal's
/// text asserted; a control per guest (no change) is accepted, and the named
/// survivors (inert at this format) are accepted. Each mutant is proved in a
/// process of its own, under its environment (the process cells: the share
/// form, the cap check), its format installed as the CLI does, its file
/// published as the CLI writes it at the default profile; this process, every format word unset, reads and verifies each file as
/// `verify` does ([`BlockLevelsFile`]). A last-level
/// mutant's file names the default profile, whose last level the verifier
/// takes: the last proof's reading refuses it. A change the prover or its
/// file writer refuses is asserted refused there, by its text. `DEFAULT_BLOCK_MUTANTS=a,b` runs those alone. Prints a
/// `DEFAULT BLOCK MUTANT` line a mutant. The GPU tier runs it alone
/// (`.config/cuda-identity-tests.txt`); at production the posture-bound rows
/// run in [`the_production_mutants_are_refused_by_the_default_verifier`].
#[cfg(feature = "test-security")]
#[test]
#[ignore = "proves a small block once per prover-side constant; box tier"]
fn a_proof_with_one_constant_moved_is_refused_by_the_default_verifier() {
    let only: Option<Vec<String>> = std::env::var("DEFAULT_BLOCK_MUTANTS")
        .ok()
        .map(|list| list.split(',').map(|n| n.trim().to_string()).collect());
    run_mutants(only);
}

/// The mutants whose verdict differs by posture, with their control, run at
/// production: `grind-bits-20` is inert at the test posture (its grind is
/// capped at 8 bits either way) and refused here.
#[cfg(not(feature = "test-security"))]
const PRODUCTION_MUTANTS: [&str; 2] = ["control", "grind-bits-20"];

/// ★ Box tier, at production (the production-posture list,
/// `.config/production-posture-tests.txt`): [`PRODUCTION_MUTANTS`], each
/// proved in a process of its own and verified here, as the test-posture
/// suite does them.
#[cfg(not(feature = "test-security"))]
#[test]
#[ignore = "proves a small block twice at production; box tier"]
fn the_production_mutants_are_refused_by_the_default_verifier() {
    run_mutants(Some(
        PRODUCTION_MUTANTS.iter().map(|n| n.to_string()).collect(),
    ));
}

/// Every mutant `only` names (every one when `None`), proved in a process of
/// its own and verified in this one; asserts each verdict as pinned.
fn run_mutants(only: Option<Vec<String>>) {
    if let Some(only) = &only {
        for name in only {
            assert!(
                MUTANTS.iter().any(|m| m.name == name.as_str()),
                "no mutant {name}"
            );
        }
    }
    let dir = std::env::temp_dir().join(format!("default-block-mutants-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let mut wrong = Vec::new();
    for m in MUTANTS {
        if only
            .as_ref()
            .is_some_and(|only| !only.iter().any(|n| n == m.name))
        {
            continue;
        }
        let path = dir.join(format!("{}.lvblock", m.name));
        let mut env: Vec<(&str, String)> = m.env.iter().map(|&(w, v)| (w, v.to_string())).collect();
        env.extend([
            ("DEFAULT_BLOCK_CHILD", "mutant".to_string()),
            ("DEFAULT_BLOCK_MUTANT", m.name.to_string()),
            (
                "DEFAULT_BLOCK_MUTANT_FILE",
                path.to_str().expect("a UTF-8 path").to_string(),
            ),
        ]);
        let t = std::time::Instant::now();
        let (ok, stdout, stderr) = child(
            "lfm::default_block_tests::a_default_block_mutant_in_its_own_process",
            &env,
        );
        let prove_secs = t.elapsed().as_secs_f64();
        // A tail row's lean row counts a level and a digest row's control, as
        // its child printed them.
        for line in stdout
            .lines()
            .filter(|l| l.starts_with("LEAN TAIL") || l.starts_with(DIGEST_CONTROL))
        {
            println!("DEFAULT BLOCK MUTANT {} {line}", m.name);
        }
        let elf = crate::test_utils::asm_elf_bytes(m.guest);
        let check = |path: &std::path::Path| -> String {
            let bytes = std::fs::read(path).expect("the mutant's file");
            verdict(
                BlockLevelsFile::from_published(&bytes, None)
                    .and_then(|(level, f)| f.verify_compression(&elf, level)),
            )
        };
        let t = std::time::Instant::now();
        let got = if ok {
            check(&path)
        } else {
            stdout
                .lines()
                .chain(stderr.lines())
                .find_map(|l| l.find("PROVER REFUSED").map(|at| l[at..].to_string()))
                .unwrap_or_else(|| "the child failed without a reason".to_string())
        };
        let verify_secs = t.elapsed().as_secs_f64();
        // The levels a tail row's child measured moving: level 1 among them.
        let level_1_moved = stdout
            .lines()
            .find(|l| l.starts_with(TAIL_MOVES))
            .map(|l| l.contains(": [1"));
        let want = match m.expect {
            Expect::RefusedAtProduction(_, why) if crate::security_posture::TEST_POSTURE => {
                Expect::Inert(why)
            }
            Expect::RefusedAtProduction(want, _) => *want,
            Expect::RefusedByTheMovedLevels => match level_1_moved {
                Some(true) => Expect::RefusedByLevel1OrTheLastProof,
                Some(false) => Expect::RefusedByTheLastProof,
                None => Expect::Refused(&[]),
            },
            other => other,
        };
        let (matched, reason) = match want {
            Expect::Refused(texts) => (
                got.starts_with("REFUSED") && texts.iter().any(|t| got.contains(t)),
                "",
            ),
            Expect::Inert(why) => (got == "ACCEPTED", why),
            // A prover that refuses writes no file.
            Expect::ProverRefuses(texts) => (
                got.starts_with("PROVER REFUSED")
                    && texts.iter().any(|t| got.contains(t))
                    && !path.exists(),
                "",
            ),
            Expect::RefusedByTheLastProof => (
                got.starts_with("REFUSED")
                    && !got.contains("statement:")
                    && !got.contains(GROUP_COUNT_DIFFERS)
                    && !got.contains(GROUP_HEIGHT_DIFFERS)
                    && !got.contains("LVLF"),
                "",
            ),
            Expect::RefusedByLevel1OrTheLastProof => (
                got.starts_with("REFUSED") && !got.contains("statement:") && !got.contains("LVLF"),
                "",
            ),
            Expect::RefusedByTheDerivedDigest => (
                got.starts_with("REFUSED")
                    && got.contains(DOES_NOT_VERIFY)
                    && stdout
                        .lines()
                        .any(|l| l == format!("{DIGEST_CONTROL} accepted")),
                "",
            ),
            Expect::RefusedAtProduction(..) | Expect::RefusedByTheMovedLevels => {
                unreachable!("resolved above")
            }
        };
        println!(
            "DEFAULT BLOCK MUTANT {} (row {}, {}): {got} · expected {want:?}{} · {} · prove \
             {prove_secs:.1}s verify {verify_secs:.1}s",
            m.name,
            m.row,
            m.guest,
            if reason.is_empty() {
                String::new()
            } else {
                format!(" (inert: {reason})")
            },
            if matched { "OK" } else { "WRONG" },
        );
        if !matched {
            println!("DEFAULT BLOCK MUTANT {} child stdout:\n{stdout}", m.name);
            println!("DEFAULT BLOCK MUTANT {} child stderr:\n{stderr}", m.name);
            wrong.push(m.name);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "mutants not as pinned: {wrong:?}");
}

/// Run by [`a_proof_with_one_constant_moved_is_refused_by_the_default_verifier`]:
/// one mutant proved as the CLI proves the default block, its one constant
/// changed, and its file written.
#[test]
#[ignore = "run in a process of its own by a_proof_with_one_constant_moved_is_refused_by_the_default_verifier"]
fn a_default_block_mutant_in_its_own_process() {
    assert_eq!(
        std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
        Ok("mutant"),
        "run by its parent"
    );
    let name = std::env::var("DEFAULT_BLOCK_MUTANT").expect("a mutant's name");
    let path = std::env::var("DEFAULT_BLOCK_MUTANT_FILE").expect("a file's path");
    let m = MUTANTS
        .iter()
        .find(|m| m.name == name)
        .unwrap_or_else(|| panic!("no mutant {name}"));
    let mut c = Change::none();
    (m.change)(&mut c);
    super::levels::LEVEL_RATE_FOUR_FOR_TEST
        .store(c.level_rate_four, std::sync::atomic::Ordering::Relaxed);
    let _forgery = c.forge_level.map(super::levels::test_hooks::forge_level);
    let _digest = super::wlfm_leg::faults::set_digest(c.digest_fault);
    let _columns = c
        .fault_level1_columns
        .then(super::levels::test_hooks::fault_level1_columns);
    if let Some(t) = c.tail_log {
        super::b3l_tables::test_tail::set_in_a_mutant_process(t);
    }
    if c.base_cap.is_some() || c.base_final.is_some() {
        crate::block_whir::test_base::set_in_a_mutant_process(c.base_cap, c.base_final);
    }
    let _last = super::last_level::set_last_level_for_test(c.last);
    let elf = crate::test_utils::asm_elf_bytes(m.guest);
    let input = m.input.bytes();
    let run = crate::zf_format::ZfFormat::install(c.format.zf)
        .and_then(|_| {
            super::levels::prove_block_levels_format(
                &elf,
                &input,
                &super::proof::block_base_options_under(&c.format.zf),
                &c.format,
                &crate::block_whir::BlockOptions::production(),
                c.stop,
                true,
                true,
                false,
                c.last,
                true,
            )
        })
        .unwrap_or_else(|e| panic!("PROVER REFUSED: {e}"));
    if let Some(t) = c.tail_log {
        let moves = lean_tail_moves(&run, t);
        let mut levels: Vec<usize> = moves.iter().map(|&(k, _)| k).collect();
        levels.dedup();
        println!("{TAIL_MOVES} {t}: {levels:?}");
        // Not "PROVER REFUSED": a vacuous row (no level's cut moves, so its
        // file is an honest one) fails as the child's own failure, never as a
        // verdict; the owner follows from the levels (`run_mutants`).
        assert!(
            !levels.is_empty(),
            "{name}: no level's lean cut moves at {t}: the row is vacuous"
        );
    }
    if matches!(m.expect, Expect::RefusedByTheDerivedDigest) {
        // The forged level a digested one: its columns are digested at the
        // file's points, not checked as the last level's own.
        if let Some(k) = c.forge_level {
            assert!(
                run.digested_points.len() >= k,
                "{name}: level {k} is not digested ({} digested levels): the row is vacuous",
                run.digested_points.len()
            );
        }
        println!("{}", digest_control(&run));
    }
    // The file as `prove` publishes it at the default profile (a tail row's
    // keeps today's version, so only its cut differs), or with the row's own
    // version byte in its place.
    let level = ProofCompression::DEFAULT;
    let mut file = BlockLevelsFile::of_compression(&run, level)
        .unwrap_or_else(|e| panic!("PROVER REFUSED: the file: {e}"));
    assert_eq!(
        file.last_level[4],
        super::last_level::LAST_FILE_VERSION_COMPRESSION,
        "{name}: the published version"
    );
    if let Some(v) = c.file_version {
        file.last_level[4] = v;
    }
    let bytes = file
        .to_published_bytes(level)
        .unwrap_or_else(|e| panic!("PROVER REFUSED: the published file: {e}"));
    std::fs::write(&path, bytes).expect("write the mutant's file");
}

/// ★ Cross-posture (`make test-cross-posture`): the default block proved and
/// published by the test build, and accepted by it, is refused by the
/// production build's default verifier, its statement the same block's: by
/// the first check of level 1, its group points' shape (the production
/// build's level 1 has other tables than the test build's), or the last
/// proof. The test build proves without installing the process format (the
/// other exchanges share its process).
#[test]
#[ignore = "proves a small default block in the test build; run make test-cross-posture"]
fn the_default_block_file_rejects_test_posture() {
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    let level = ProofCompression::DEFAULT;
    let bytes = if crate::security_posture::TEST_POSTURE {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let run = super::levels::prove_block_levels_format(
            &elf,
            &[],
            &super::proof::block_base_options_under(&format.zf),
            &format,
            &crate::block_whir::BlockOptions::production(),
            level.stop(),
            true,
            true,
            false,
            level.last(),
            true,
        )
        .expect("the test build proves the default block");
        let bytes = BlockLevelsFile::of_compression(&run, level)
            .and_then(|f| f.to_published_bytes(level))
            .expect("the file");
        BlockLevelsFile::from_published(&bytes, Some(level))
            .and_then(|(level, f)| f.verify_compression(&elf, level))
            .expect("the test build accepts its own default block");
        bytes
    } else {
        Vec::new()
    };
    crate::security_posture::exchange_test_proof("default-block", &bytes, |foreign| {
        let (level, file) =
            BlockLevelsFile::from_published(foreign, Some(level)).expect("decode the TEST file");
        let refused = file
            .verify_compression(&elf, level)
            .expect_err("production accepted the TEST default block");
        println!("DEFAULT BLOCK CROSS POSTURE: {refused}");
        assert!(
            !refused.contains("statement:") && !refused.contains("LVLF"),
            "refused by level 1 or the last proof: {refused}"
        );
    });
}

// ================== the verifier's derivation reads no word ==================

/// The scheduling words a level's column build reads in a prover's process,
/// each in a child of [`the_verifiers_level_columns_read_no_word`]: its name
/// and environment.
const COLUMN_WORD_CHILDREN: [(&str, &[(&str, &str)]); 5] = [
    ("default", &[]),
    ("tiled-off", &[("LAMBDA_VM_LEVELS_COLUMNS_TILED", "0")]),
    ("tiled-on", &[("LAMBDA_VM_LEVELS_COLUMNS_TILED", "1")]),
    (
        "par",
        &[
            ("LAMBDA_VM_LEVELS_PREPARE_PAR", "1"),
            ("LAMBDA_VM_LEVELS_COLUMNS_TILED", "0"),
        ],
    ),
    ("layouts-off", &[("LAMBDA_VM_LEVELS_PREPARE_PARALLEL", "0")]),
];

/// ★ The verifier's level derivation reads no scheduling word: in processes
/// whose `LAMBDA_VM_LEVELS_COLUMNS_TILED`, `LAMBDA_VM_LEVELS_PREPARE_PAR` or
/// `LAMBDA_VM_LEVELS_PREPARE_PARALLEL` is set off its default (each child
/// checks the word took in the prover's column build), a verifier's levels
/// built from one program (the stacked binding of level 1 and the evaluated
/// one of the last level, chips cut into several chunks) have the default
/// process's identities and stack roots, and the prover's build under the
/// word has them too.
#[test]
fn the_verifiers_level_columns_read_no_word() {
    // The derivation's level build passes the verifier's column build on the
    // host, the process's on the card (read from the source).
    let levels = include_str!("levels.rs");
    let body = |name: &str| -> &str {
        let at = levels
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("{name}"));
        &levels[at..at + levels[at..].find("\n}\n").expect("its end")]
    };
    assert!(
        body("build_level").contains("build_level_bound(program, rounds, on_host, at, last, None)"),
        "build_level is the bound build with no statement"
    );
    for (name, call) in [
        (
            "build_level_bound",
            "build_of_program(&program, rounds, on_host, at, last, bound)?",
        ),
        (
            "build_level_admitting",
            "build_of_program(&program, rounds, true, at, last, bound)",
        ),
    ] {
        assert!(
            body(name).contains(call) && !body(name).contains("prepare_wlfm"),
            "{name} must build through `{call}`"
        );
    }
    let build_level = body("build_of_program");
    for call in [
        "(StackPlace::Host, super::wlfm::ColumnBuild::VERIFIER)",
        "(StackPlace::Card, super::wlfm::ColumnBuild::process())",
        "prepare_wlfm_built(",
    ] {
        assert!(
            build_level.contains(call),
            "build_of_program must contain `{call}`"
        );
    }
    assert!(
        !build_level.contains("prepare_wlfm_rounds("),
        "build_of_program builds through the process's words"
    );
    let mut ids: Vec<(&str, String)> = Vec::new();
    for (scenario, words) in COLUMN_WORD_CHILDREN {
        let mut env: Vec<(&str, String)> = words.iter().map(|&(w, v)| (w, v.to_string())).collect();
        env.push(("DEFAULT_BLOCK_CHILD", "columns".to_string()));
        env.push(("DEFAULT_BLOCK_COLUMNS", scenario.to_string()));
        let (ok, stdout, stderr) = child(
            "lfm::default_block_tests::the_verifiers_level_columns_in_a_process_of_its_own",
            &env,
        );
        assert!(ok, "the {scenario} child:\n{stdout}\n{stderr}");
        // The child's line may follow libtest's `test … ` on the same line.
        const IDS: &str = "VERIFIER LEVEL IDS: ";
        let line = stdout
            .lines()
            .find_map(|l| l.find(IDS).map(|at| &l[at + IDS.len()..]))
            .unwrap_or_else(|| panic!("the {scenario} child prints its ids:\n{stdout}"));
        println!("{scenario}: {line}");
        ids.push((scenario, line.to_string()));
    }
    let default = &ids[0].1;
    for (scenario, line) in &ids {
        assert_eq!(line, default, "the verifier's levels under {scenario}");
    }
}

/// Run by [`the_verifiers_level_columns_read_no_word`].
#[test]
#[ignore = "run in a process of its own by the_verifiers_level_columns_read_no_word"]
fn the_verifiers_level_columns_in_a_process_of_its_own() {
    use super::wlfm::ColumnBuild;

    assert_eq!(
        std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
        Ok("columns"),
        "run by its parent"
    );
    let scenario = std::env::var("DEFAULT_BLOCK_COLUMNS").expect("a scenario");
    let process = ColumnBuild::process();
    let took = match scenario.as_str() {
        // Unset: by tiles on one thread, prove layouts made beside.
        "default" => {
            process
                == ColumnBuild {
                    layouts: true,
                    ..ColumnBuild::VERIFIER
                }
        }
        "tiled-off" => !process.tiled,
        "tiled-on" => process.tiled,
        "par" => process.par && !process.tiled,
        "layouts-off" => !process.layouts,
        other => panic!("no scenario {other}"),
    };
    assert!(took, "{scenario}: the prover's column build {process:?}");
    let _chunks = super::wlfm::test_format::set_chunk_log(2);
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };
    let mut line = Vec::new();
    for index in [1usize, 2] {
        let level = super::levels::build_level(
            super::b3l_wlfm_tests::honest(),
            None,
            true,
            (LevelStop::DEFAULT, index),
            DEFAULT_BLOCK_LAST,
        )
        .unwrap_or_else(|e| panic!("{scenario}: the verifier's level {index}: {e}"));
        let a = &level.build.artifacts;
        assert!(
            a.lfm_chunks.iter().any(|c| c.len() > 1),
            "{scenario}: a chip cut into chunks"
        );
        let roots: Vec<String> = a
            .stacks
            .iter()
            .flat_map(|s| s.roots.iter().map(|r| hex(r)))
            .collect();
        line.push(format!(
            "level {index} {:?} id {} roots [{}]",
            a.prep,
            hex(&a.program_id),
            roots.join(",")
        ));
        // Level 1 digested and the last level bound to the statement (level
        // 1 bound by evaluation): their identities hold no column, so their
        // columns themselves, every value, are compared.
        {
            let digested = super::levels::build_level_bound(
                super::b3l_wlfm_tests::honest_with_the_sink(),
                None,
                true,
                (LevelStop::DEFAULT, index),
                DEFAULT_BLOCK_LAST,
                Some([5u8; 32]),
            )
            .unwrap_or_else(|e| panic!("{scenario}: the verifier's digested level 1: {e}"));
            let d = &digested.build.artifacts;
            let mut h = blake3::Hasher::new();
            for column in d.evaluated.iter().flatten() {
                for v in column.evals() {
                    use math::field::traits::IsPrimeField;
                    let v = crate::tables::types::GoldilocksField::canonical(v.value());
                    h.update(&v.to_le_bytes());
                }
            }
            line.push(format!(
                "level {index} {:?} id {} columns {}",
                d.prep,
                hex(&d.program_id),
                h.finalize().to_hex()
            ));
        }
        // The prover's build under this process's words: the same identity.
        let program = super::b3l_wlfm_tests::honest();
        let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
        let levers = super::levels::levers_for(DEFAULT_BLOCK_LAST, index == 2);
        let prover = super::wlfm::prepare_wlfm_rounds(
            &program,
            hasher,
            super::levels::LEVEL_RATE,
            levers,
            None,
        )
        .and_then(|pre| pre.commit(super::wlfm::StackPlace::Host))
        .unwrap_or_else(|e| panic!("{scenario}: the prover's level {index}: {e}"));
        assert_eq!(
            prover.artifacts.program_id, a.program_id,
            "{scenario}: level {index}: the prover's build under the words"
        );
    }
    println!("VERIFIER LEVEL IDS: {}", line.join(" · "));
}

/// Instrument (box): the default verifier's level-1 plan on a real block
/// (`BLOCK_WHIR_ELF`, `BLOCK_WHIR_INPUT`, proved once by the default prover),
/// derived with and without measuring each group's chip rows (the verifier
/// before and after it stopped measuring; the same programs either way), two
/// rounds each, and the whole default verification of the block's file.
/// Prints `VERIFY PLAN` and `VERIFY WHOLE` lines. Installs the process
/// format: run alone, with `DEFAULT_BLOCK_CHILD=instrument` set.
#[test]
#[ignore = "instrument: a real block through the default entries; box only, run alone with --exact"]
fn the_default_verifiers_plan_with_and_without_measuring_on_a_real_block() {
    let read = |word: &str| {
        std::fs::read(std::env::var(word).unwrap_or_else(|_| panic!("{word}")))
            .unwrap_or_else(|e| panic!("{word}: {e}"))
    };
    let (elf, input) = (read("BLOCK_WHIR_ELF"), read("BLOCK_WHIR_INPUT"));
    let level = ProofCompression::DEFAULT;
    let run = super::levels::prove_blake3_block_compression(&elf, &input, level, true)
        .expect("the block proves");
    let file = BlockLevelsFile::of_compression(&run, level).expect("the block's file");
    drop(run);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    for round in 1..=2 {
        for measure in [true, false] {
            let t = std::time::Instant::now();
            let plan = super::levels::level_plan_measured(
                &elf,
                &opts,
                &format,
                file.statement.view(),
                None,
                measure,
            )
            .expect("the verifier's plan");
            println!(
                "VERIFY PLAN round {round} measure {measure}: {:.3}s · {} groups · chip rows of {} \
                 groups",
                t.elapsed().as_secs_f64(),
                plan.costs().len(),
                plan.chip_loads().0.len()
            );
        }
    }
    let t = std::time::Instant::now();
    file.verify_compression(&elf, level)
        .expect("the default verifier accepts the block");
    println!("VERIFY WHOLE: {:.3}s", t.elapsed().as_secs_f64());
}

/// Instrument (box): level 1 of a real block's published file
/// (`VERIFY_PIECES_FILE`, as `prove` writes it at the default profile, and
/// `BLOCK_WHIR_ELF`)
/// derived both ways from the file's statement: the whole program built with
/// its columns, and in pieces as the verifier derives it
/// ([`super::levels::level1_in_pieces`]). The shape field by field, the
/// identity, the tables and every column at the file's points and at seeded
/// points must agree; then the file is verified. Prints `PIECES ORACLE`
/// lines with each derivation's seconds and the process's peak resident set
/// after each. Build it at the file's posture (a production file: no
/// `test-security`).
#[test]
#[ignore = "instrument: a real block's file; box only, run alone with --exact"]
fn level_1_in_pieces_is_the_whole_derivation_on_a_real_block() {
    let read = |word: &str| {
        std::fs::read(std::env::var(word).unwrap_or_else(|_| panic!("{word}")))
            .unwrap_or_else(|e| panic!("{word}: {e}"))
    };
    let peak = || {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("VmHWM:"))
                    .map(|v| v.trim().to_string())
            })
            .unwrap_or_else(|| "n/a".into())
    };
    let (elf, bytes) = (read("BLOCK_WHIR_ELF"), read("VERIFY_PIECES_FILE"));
    let (level, file) =
        BlockLevelsFile::from_published(&bytes, Some(ProofCompression::DEFAULT)).expect("a file");
    drop(bytes);
    let group_points = published_level_1_points(&file);
    let plan = super::levels::verifier_level_plan(
        &elf,
        &crate::block_whir::BlockFormat::DEFAULT,
        file.statement.view(),
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan");
    let t0 = std::time::Instant::now();
    let mut lap = super::verify_stamps::Lap::start();
    let t = std::time::Instant::now();
    let (from_file, file_points) = super::levels::level1_in_pieces(
        &plan,
        LevelStop::DEFAULT,
        DEFAULT_BLOCK_LAST,
        &group_points,
        true,
        &mut lap,
    )
    .expect("level 1 in pieces at the file's points");
    println!(
        "PIECES ORACLE pieces: {:.3}s · peak {}",
        t.elapsed().as_secs_f64(),
        peak()
    );
    let seeded: Vec<Vec<crate::tables::types::FEE>> = file_points
        .iter()
        .enumerate()
        .map(|(k, p)| {
            (0..p.len())
                .map(|j| {
                    let v = |s: u64| {
                        crate::tables::types::FE::from(s.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    };
                    let base = (k as u64) << 32 | j as u64;
                    crate::tables::types::fee3([v(base + 1), v(base + 2), v(base + 3)])
                })
                .collect()
        })
        .collect();
    let t = std::time::Instant::now();
    let pieces = [
        from_file,
        super::levels::level1_in_pieces(
            &plan,
            LevelStop::DEFAULT,
            DEFAULT_BLOCK_LAST,
            &seeded,
            false,
            &mut lap,
        )
        .expect("level 1 in pieces at seeded points")
        .0,
    ];
    println!(
        "PIECES ORACLE pieces: {:.3}s · peak {}",
        t.elapsed().as_secs_f64(),
        peak()
    );
    let t_whole = std::time::Instant::now();
    let whole = super::levels::build_level_bound(
        plan.closed_block_program().expect("level 1"),
        super::levels::level_rounds(&plan),
        true,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        Some(*plan.id()),
    )
    .expect("level 1 whole")
    .build
    .artifacts;
    println!(
        "PIECES ORACLE whole: {:.3}s · peak {}",
        t_whole.elapsed().as_secs_f64(),
        peak()
    );
    let tables = whole.digested_tables();
    for ((build, got_tables, values), points) in pieces.iter().zip([&file_points, &seeded]) {
        assert_eq!(
            format!("{:?}", whole.without_columns()),
            format!("{:?}", build.artifacts),
            "the shape"
        );
        assert_eq!(whole.program_id, build.artifacts.program_id, "the identity");
        assert_eq!(&tables, got_tables, "the tables");
        for ((&(t, _, _), point), got) in tables.iter().zip(points.iter()).zip(values) {
            let want = super::wlfm::evaluate_columns_at(&whole.evaluated[t], point)
                .expect("the whole columns");
            assert_eq!(&want, got, "table {t}'s columns");
        }
    }
    drop(whole);
    let t = std::time::Instant::now();
    file.verify_compression(&elf, level)
        .expect("the default verifier accepts the block");
    println!(
        "PIECES ORACLE: {} tables agree at the file's and seeded points · verify {:.3}s · all \
         {:.3}s",
        tables.len(),
        t.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
}

/// Instrument (box): what level 1 in pieces costs on a real block's file
/// (`VERIFY_PIECES_FILE`, `BLOCK_WHIR_ELF`), in a process of its own a run:
/// the count pass alone on `VP_COUNT_WORKERS` threads (its seconds and the
/// process's resident set and peak before and after), then the fold pass's
/// emission alone (one builder, sealed after each part, every piece
/// dropped), then the whole derivation in pieces with its census (the fold
/// pass's emission, queue, worker seconds) on `VP_FOLD_WORKERS` workers
/// (the verifier's count when unset). Prints `PIECES COST` lines.
#[test]
#[ignore = "instrument: a real block's file; box only, run alone with --exact"]
fn level_1_in_pieces_costs_on_a_real_block() {
    let read = |word: &str| {
        std::fs::read(std::env::var(word).unwrap_or_else(|_| panic!("{word}")))
            .unwrap_or_else(|e| panic!("{word}: {e}"))
    };
    let workers: usize = std::env::var("VP_COUNT_WORKERS")
        .ok()
        .and_then(|w| w.parse().ok())
        .unwrap_or(8);
    // The fold pass's workers (`VP_FOLD_WORKERS`; the verifier's own count
    // otherwise), set on this thread for the derivation below.
    let fold_workers: Option<usize> = std::env::var("VP_FOLD_WORKERS")
        .ok()
        .and_then(|w| w.parse().ok());
    super::levels::FOLD_WORKERS_FOR_TEST.with(|c| c.set(fold_workers));
    let (elf, bytes) = (read("BLOCK_WHIR_ELF"), read("VERIFY_PIECES_FILE"));
    let (_, file) =
        BlockLevelsFile::from_published(&bytes, Some(ProofCompression::DEFAULT)).expect("a file");
    drop(bytes);
    let points = published_level_1_points(&file);
    let plan = super::levels::verifier_level_plan(
        &elf,
        &crate::block_whir::BlockFormat::DEFAULT,
        file.statement.view(),
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan");
    pieces_costs(&plan, &points, true, workers);
}

/// Level 1's group points as a published file carries them (one a group).
fn published_level_1_points(file: &BlockLevelsFile) -> Vec<Vec<crate::tables::types::FEE>> {
    let (mut sets, _) = super::last_level::take_group_point_sets(
        &file.last_level[LAST_FILE_HEADER..],
        1,
        super::levels::MAX_LEVELS - 1,
    )
    .expect("the file's group points");
    sets.swap_remove(0)
}

/// [`level_1_in_pieces_costs_on_a_real_block`]'s measurements on `plan` at
/// `points` (one a group when `grouped`), the count pass on `workers`
/// threads.
fn pieces_costs(
    plan: &super::whir_block::WhirBlockPlan,
    points: &[Vec<crate::tables::types::FEE>],
    grouped: bool,
    workers: usize,
) {
    let memory = || {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let field = |f: &str| {
            status
                .lines()
                .find_map(|l| l.strip_prefix(f))
                .map_or("n/a".to_string(), |v| v.trim().to_string())
        };
        format!("resident {} peak {}", field("VmRSS:"), field("VmHWM:"))
    };
    println!("PIECES COST plan: {}", memory());
    let t = std::time::Instant::now();
    let counts = plan
        .count_closed_block_parts(workers)
        .expect("the count pass");
    let secs = t.elapsed().as_secs_f64();
    let mut each: Vec<f64> = counts.stats.iter().map(|s| s.secs).collect();
    each.sort_by(f64::total_cmp);
    println!(
        "PIECES COST count pass on {workers} threads: {secs:.3}s · groups' seconds sum {:.3} max \
         {:.3} · largest builder {} instructions, {} addresses · {}",
        each.iter().sum::<f64>(),
        each.last().copied().unwrap_or(0.0),
        counts.stats.iter().map(|s| s.instrs).max().unwrap_or(0),
        counts.stats.iter().map(|s| s.addrs).max().unwrap_or(0),
        memory()
    );
    drop(counts);
    let t = std::time::Instant::now();
    let mut b = plan.closed_block_builder();
    let mut parts = 0usize;
    plan.emit_closed_block_parts(&mut b, |b, _| {
        drop(b.seal());
        parts += 1;
        Ok(())
    })
    .expect("the emission");
    println!(
        "PIECES COST fold-pass emission alone (one builder, {parts} seals, pieces dropped): \
         {:.3}s · {}",
        t.elapsed().as_secs_f64(),
        memory()
    );
    let ((), stamps, census) = super::verify_stamps::record_with_census(|| {
        let mut lap = super::verify_stamps::Lap::start();
        super::levels::level1_in_pieces(
            plan,
            LevelStop::DEFAULT,
            DEFAULT_BLOCK_LAST,
            points,
            grouped,
            &mut lap,
        )
        .map(|_| ())
        .expect("level 1 in pieces")
    });
    for s in stamps {
        println!("PIECES COST step {} {:.3}s", s.step, s.secs);
    }
    for line in census {
        println!("PIECES COST census {line}");
    }
    // Where a piece's check spends its time: every piece checked once more
    // on this thread, timed by section.
    {
        use super::pieces::consume_timing;
        let counts = plan.count_closed_block_parts(8).expect("the count pass");
        let b3_lean = plan.closed_block_builder().b3_lean();
        let pieces = super::pieces::plan_pieces(&counts, b3_lean).expect("the plan");
        let rows = super::wlfm::ProgramRows {
            greedy_lean_tail: false,
            lean_tail: super::levels::level_lean_tail(1),
            real: pieces.totals,
            width: super::compiler::emit_rows(&[], 0, 0)
                .into_array()
                .map(|b| b.width),
        };
        let (tables, _, _) = super::wlfm::table_rows(
            &rows,
            super::wlfm::wlfm_chunk_log(),
            &super::levels::level_cuts(1),
        )
        .expect("the tables");
        let counts_of: Vec<usize> = {
            let build = super::levels::build_level_shape(
                &rows,
                super::levels::level_rounds(plan),
                (LevelStop::DEFAULT, 1),
                DEFAULT_BLOCK_LAST,
                Some(*plan.id()),
            )
            .expect("the shape");
            build.artifacts.counts.clone()
        };
        let frame =
            super::pieces::LevelFrame::new(tables, &counts_of, points, pieces.totals, b3_lean)
                .expect("the frame");
        let _ = consume_timing::take();
        let mut b = plan.closed_block_builder();
        let (mut k, mut instrs) = (0usize, 0usize);
        let t = std::time::Instant::now();
        plan.emit_closed_block_parts(&mut b, |b, part| {
            let piece = b.seal();
            if let super::whir_block::ClosedPart::Group { outputs } = part {
                instrs += piece.instrs.len();
                let declared: Vec<u64> = outputs
                    .iter()
                    .flat_map(|(p, q)| [p.addr().0, q.addr().0])
                    .collect();
                super::pieces::consume(piece, &pieces.starts[k], &frame, &declared, &[])
                    .map_err(|r| r.text())?;
            }
            k += 1;
            Ok(())
        })
        .expect("every group piece checks");
        let totals = consume_timing::take();
        let all: f64 = totals.iter().sum();
        println!(
            "PIECES COST a piece's check, every group on one thread: {all:.3} CPU-s for {instrs} \
             instructions ({:.0} ns an instruction; emission included in the wall {:.3}s)",
            1e9 * all / instrs.max(1) as f64,
            t.elapsed().as_secs_f64()
        );
        for (name, secs) in consume_timing::SECTIONS.iter().zip(totals) {
            println!(
                "PIECES COST check section {name}: {secs:.3}s = {:.1}% ({:.0} ns an instruction)",
                100.0 * secs / all.max(1e-9),
                1e9 * secs / instrs.max(1) as f64
            );
        }
    }
    println!("PIECES COST end: {}", memory());
}

/// [`pieces_costs`] on the pinned level-1 fixture at seeded points: the
/// instrument's dry run.
#[test]
#[ignore = "instrument: the cost instrument's dry run on the fixture"]
fn level_1_in_pieces_costs_on_the_fixture() {
    let plan = super::whir_block::words_tests::default_level_1_fixture_plan();
    let level = super::levels::build_level_bound(
        plan.closed_block_program().expect("level 1"),
        super::levels::level_rounds(&plan),
        true,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        Some(*plan.id()),
    )
    .expect("level 1");
    let points: Vec<Vec<crate::tables::types::FEE>> = level
        .build
        .artifacts
        .digested_tables()
        .iter()
        .map(|&(_, n, _)| {
            (0..n)
                .map(|j| {
                    let v = crate::tables::types::FE::from(j as u64 + 3);
                    crate::tables::types::fee3([v, v + v, v * v])
                })
                .collect()
        })
        .collect();
    drop(level);
    pieces_costs(&plan, &points, false, 4);
}

// ============== the word chips through the default entry ====================

/// Level 1's closed program over `proof` executed: its execution's verdict
/// (the in-guest verifier of the base).
#[cfg(feature = "test-security")]
fn level_1_runs(
    plan: &super::whir_block::WhirBlockPlan,
    proof: &crate::block_whir::BlockWhirProof,
) -> Result<(), String> {
    let program = plan.closed_block_program()?;
    let arenas = super::whir_block::block_leaf_arena(plan, proof, 0)?;
    super::executor::execute(&program, &arenas)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

/// The default verifier's level-1 plan of `statement`.
#[cfg(feature = "test-security")]
fn default_plan(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
) -> super::whir_block::WhirBlockPlan {
    super::levels::verifier_level_plan(
        elf,
        &crate::block_whir::BlockFormat::DEFAULT,
        statement,
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan")
}

/// The host verifier's verdict on a default-format base `proof` under
/// `checks`.
#[cfg(feature = "test-security")]
fn base_verdict(
    proof: &crate::block_whir::BlockWhirProof,
    elf: &[u8],
    checks: stark::multilinear_table::batched::VerifierChecks,
) -> String {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    match crate::block_whir::verify_block_whir_traced(proof, elf, &opts, &format, checks) {
        Ok(Ok(())) => "ACCEPTED".to_string(),
        Ok(Err(refusal)) => format!("REFUSED: {refusal:?}"),
        Err(e) => format!("REFUSED: {e:?}"),
    }
}

/// ★ Box tier, at the test posture: the word chips at the default format,
/// through the default entry, each in a process of its own
/// ([`child`]):
/// - `test_keccak256` (KECCAK_W, KECCAK_RND and its LOCAL_BYTES),
///   `test_ecrec` (ECREC_W and ECDAS) and `test_jumpdest` (JUMPDEST and its
///   step table, the leaf's closed-form route) proved by
///   [`super::levels::prove_blake3_block_compression`] and their CLI files
///   accepted; level 1's program, as the default verifier derives it,
///   executes over each honest base; one value of the chip's table in the base
///   proof (its first committed factor's value at the argue's point) changed
///   is refused by the host verifier at the argue's batch check and leaves
///   level 1 no execution;
/// - an ECREC_W table forged in the prover (the first call's chains with
///   their scalars swapped, `trace_builder::FORGE_ECREC_SWAPPED_CHAINS`,
///   every constraint holding) proves at the default format, and is refused
///   by the host verifier on the bus balance alone (it verifies with that
///   check off); level 1 has no execution over it, and the default entry
///   does not prove the block.
///
/// Prints `DEFAULT BLOCK CHIP` lines. The GPU tier runs it alone
/// (`.config/cuda-identity-tests.txt`).
#[cfg(feature = "test-security")]
#[test]
#[ignore = "proves the keccak256 and ecrec guests through the default entry; box tier"]
fn the_word_chips_through_the_default_entry_are_held_by_the_base_and_level_1() {
    for scenario in ["chips", "ecrec-forged"] {
        let (ok, stdout, stderr) = child(
            "lfm::default_block_tests::the_word_chips_in_their_own_process",
            &[("DEFAULT_BLOCK_CHILD", scenario.to_string())],
        );
        for line in stdout.lines() {
            if let Some(at) = line.find("DEFAULT BLOCK CHIP") {
                println!("{}", &line[at..]);
            }
        }
        assert!(ok, "the {scenario} child:\n{stdout}\n{stderr}");
    }
}

/// Run by
/// [`the_word_chips_through_the_default_entry_are_held_by_the_base_and_level_1`].
#[cfg(feature = "test-security")]
#[test]
#[ignore = "run in a process of its own by the_word_chips_through_the_default_entry_are_held_by_the_base_and_level_1"]
fn the_word_chips_in_their_own_process() {
    use stark::multilinear_table::batched::VerifierChecks;
    let scenario = std::env::var("DEFAULT_BLOCK_CHILD").expect("run by its parent");
    match scenario.as_str() {
        "chips" => {
            let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
            for (guest, chip) in [
                ("test_keccak256", crate::tables::keccak_w::NAME),
                ("test_ecrec", crate::tables::ecrec_w::NAME),
                ("test_jumpdest", crate::tables::jumpdest_step::NAME),
            ] {
                let elf = crate::test_utils::asm_elf_bytes(guest);
                let level = ProofCompression::DEFAULT;
                let run = super::levels::prove_blake3_block_compression(&elf, &[], level, true)
                    .unwrap_or_else(|e| panic!("{guest}: the default entry proves: {e}"));
                let bytes = BlockLevelsFile::of_compression(&run, level)
                    .and_then(|f| f.to_published_bytes(level))
                    .expect("the file");
                BlockLevelsFile::from_published(&bytes, None)
                    .and_then(|(level, f)| f.verify_compression(&elf, level))
                    .unwrap_or_else(|e| panic!("{guest}: the default verifier accepts: {e}"));
                let statement = run.base_proof.statement();
                let plan = default_plan(&elf, statement);
                let names = plan.table_names();
                let table = names
                    .iter()
                    .position(|n| n.split('[').next() == Some(chip))
                    .unwrap_or_else(|| panic!("{guest}: a {chip} table in {names:?}"));
                let (group, at) = statement
                    .groups
                    .iter()
                    .enumerate()
                    .find_map(|(g, list)| {
                        list.iter()
                            .position(|&t| t as usize == table)
                            .map(|i| (g, i))
                    })
                    .expect("the chip's table is in a group");
                assert_eq!(
                    base_verdict(&run.base_proof, &elf, VerifierChecks::ALL),
                    "ACCEPTED",
                    "{guest}: the honest base"
                );
                level_1_runs(&plan, &run.base_proof)
                    .unwrap_or_else(|e| panic!("{guest}: level 1 over the honest base: {e}"));
                let mut forged = run.base_proof.clone();
                forged.argues[group].factor_values[at][0] += crate::tables::types::FEE::one();
                let host = base_verdict(&forged, &elf, VerifierChecks::ALL);
                let level_1 = level_1_runs(&plan, &forged);
                println!(
                    "DEFAULT BLOCK CHIP {guest}: {} accepted; {chip} (table {table}, group \
                     {group}) value changed: host {host} · level 1 {:?}",
                    names.len(),
                    level_1.as_ref().err()
                );
                assert_eq!(
                    host, "REFUSED: Proof(BatchMismatch)",
                    "{guest}: the host verifier refuses the changed value at the argue's batch"
                );
                assert!(level_1.is_err(), "{guest}: level 1 executed");
            }
        }
        "ecrec-forged" => {
            use crate::tables::trace_builder::{ECREC_FORGE_TEST_LOCK, FORGE_ECREC_SWAPPED_CHAINS};
            use std::sync::atomic::Ordering;
            let _alone = ECREC_FORGE_TEST_LOCK
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let format = crate::block_whir::BlockFormat::DEFAULT;
            crate::zf_format::ZfFormat::install(format.zf).expect("install the format");
            let opts = super::proof::block_base_options_under(&format.zf);
            let elf = crate::test_utils::asm_elf_bytes("test_ecrec");
            FORGE_ECREC_SWAPPED_CHAINS.store(true, Ordering::SeqCst);
            let forged = crate::block_whir::prove_block_whir_local(
                &elf,
                &[],
                &opts,
                &format,
                &crate::block_whir::BlockOptions::production(),
            )
            .expect("the forged base proves")
            .0;
            let entry = super::levels::prove_blake3_block_compression(
                &elf,
                &[],
                ProofCompression::DEFAULT,
                true,
            )
            .err();
            FORGE_ECREC_SWAPPED_CHAINS.store(false, Ordering::SeqCst);
            assert!(
                forged.table_counts.ecrec > 0,
                "an ECREC_W table: {:?}",
                forged.table_counts
            );
            let all = base_verdict(&forged, &elf, VerifierChecks::ALL);
            let off = base_verdict(
                &forged,
                &elf,
                VerifierChecks {
                    balance: false,
                    ..VerifierChecks::ALL
                },
            );
            let level_1 = level_1_runs(&default_plan(&elf, forged.statement()), &forged);
            println!(
                "DEFAULT BLOCK CHIP ECREC_W forged (chains swapped): host {all} · without the \
                 balance {off} · level 1 {:?} · default entry {entry:?}",
                level_1.as_ref().err()
            );
            assert_eq!(all, "REFUSED: Proof(BusImbalance)", "the host verifier");
            assert_eq!(off, "ACCEPTED", "the balance is the one check");
            assert!(level_1.is_err(), "level 1 executed over the forged base");
            assert!(entry.is_some(), "the default entry proved the forged block");
        }
        other => panic!("no scenario {other}"),
    }
}

/// ★ D14 condition (c) (box CPU): a statement route-2 governance does not govern proves and
/// verifies end to end on the default path with STRAIGHT ladders (main's), and the former refusal
/// (`l1_counts::ladder_caps`, the default verifier's on this branch before D14) refuses it. The
/// F class capacity is lowered to 0 and the output pin is off on this thread (every F bin is over
/// the capacity), so governance's reason on this thread is the ladder steps (or the statement
/// rules, printed); a derivation on another thread sees the real pin and does not govern this
/// small block either (its output is not 192 bytes), so prover and verifier take the same
/// straight form.
#[test]
#[ignore = "proves a small block under the default format; box CPU"]
fn an_over_cap_statement_proves_and_verifies_with_straight_ladders() {
    use super::l1_counts::{CAP_OVERRIDE, ladder_caps};
    use super::whir_block::{R2_GOV_RULES, r2_governs_in};
    let level = ProofCompression::DEFAULT;
    let format = BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    // The output pin off on this thread too (the small guest's output is not the entry's 192
    // bytes), so this thread's governance reaches the ladder steps.
    super::whir_block::R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(true));
    CAP_OVERRIDE.with(|c| c.set(Some(('F', 0))));
    let run = super::levels::prove_blake3_block_compression(&elf, &[], level, true)
        .unwrap_or_else(|e| panic!("the default prover proves {ACCEPT_GUEST}: {e}"));
    let bytes = BlockLevelsFile::of_compression(&run, level)
        .and_then(|f| f.to_published_bytes(level))
        .expect("the CLI's file");
    let (_, file) = BlockLevelsFile::from_published(&bytes, None).expect("the file reads");
    file.verify_compression(&elf, level)
        .expect("the default verifier accepts the over-cap statement (straight ladders)");
    let (frame, _) =
        crate::block_whir::admit_block_statement(file.statement.view(), &elf, &opts, &format)
            .expect("admitted");
    let reason = r2_governs_in(&frame, &file.statement.view(), &format)
        .err()
        .expect("not governed");
    let old = ladder_caps(&frame, &format).err();
    CAP_OVERRIDE.with(|c| c.set(None));
    super::whir_block::R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
    println!("R2GOV over-cap statement: {reason}; the former refusal: {old:?}");
    assert!(
        reason.starts_with(R2_GOV_RULES[3]) || reason.starts_with(R2_GOV_RULES[4]),
        "not governed by the statement rules or the ladder steps: {reason}"
    );
    assert!(
        old.is_some_and(|e| e.contains("ladder steps, over")),
        "the former refusal refuses it"
    );
}
