//! The default block pipeline: [`super::levels::prove_blake3_block_levels`],
//! the CLI's file ([`BlockLevelsFile`]) and
//! [`super::levels::verify_blake3_block_levels_file`].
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

use super::last_level::{
    LAST_FILE_HEADER, LAST_WIRE_DEFAULT, LastLevel, last_level_file, last_level_file_with_points,
};
use super::levels::{
    DEFAULT_BLOCK_BINDING, DEFAULT_BLOCK_LAST, Level1Binding, LevelStop, blake3_block_format,
};
use super::levels_file::BlockLevelsFile;
use super::wlfm::WlfmFamily;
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
        leaf_scale,
        leaf_query,
        argue,
        group,
        keccak_rnd,
        memw_aligned,
        registers,
        memory,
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
        lfm_merge,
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
        ("zf.lfm_merge", format!("{lfm_merge:?}")),
        ("zf.base", format!("{base:?}")),
        ("group_polys", format!("{group_polys:?}")),
        ("b3_rounds", format!("{b3_rounds:?}")),
        ("max_groups", format!("{max_groups:?}")),
        ("prepared", format!("{prepared:?}")),
        ("leaf_scale", format!("{leaf_scale:?}")),
        ("leaf_query", format!("{leaf_query:?}")),
        ("argue", format!("{argue:?}")),
        ("group", format!("{group:?}")),
        ("keccak_rnd", format!("{keccak_rnd:?}")),
        ("memw_aligned", format!("{memw_aligned:?}")),
        ("registers", format!("{registers:?}")),
        ("memory", format!("{memory:?}")),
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
/// [`blake3_block_format`] (every one named, so a new field fails to compile
/// until it is pinned here), the statement tag it gives, the process cells it
/// refuses off their values (the BLAKE3 base's cap, final polynomial and
/// local lookups), the last level's format and file, the chain's stop, the
/// levels' rate, group size and chunk cap, the statement's caps and the
/// security target. A silent change of any of them fails here by name.
#[test]
fn the_default_block_format_is_pinned_constant_by_constant() {
    let f = blake3_block_format().expect("the default format");
    // Literals, so a change inside the base's constant (its hash, its 4-ary
    // cap) fails here too.
    assert_eq!(
        format!("{:?}", f.zf.base),
        "BaseFormat { hash: Blake3, arity4_cap: Off }",
        "the 7-round BLAKE3 base over binary trees"
    );
    let golden: [(&str, &str); 27] = [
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
        ("zf.lfm_merge", "true"),
        ("zf.base", "BaseFormat { hash: Blake3, arity4_cap: Off }"),
        ("group_polys", "4"),
        ("b3_rounds", "Whir { shrink: 3, caps_by_q: true }"),
        ("max_groups", "1024"),
        ("prepared", "true"),
        ("leaf_scale", "DoubledOneTop"),
        ("leaf_query", "Lean"),
        (
            "argue",
            "Batched { bin_log_cells: 26, pack: Chunks { tree_log_cells: 22 }, ladder: Double }",
        ),
        ("group", "Indexed"),
        ("keccak_rnd", "LeanLocal"),
        ("memw_aligned", "Limbs"),
        ("registers", "InRow"),
        ("memory", "Words"),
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
        "LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V3/B3R7/C8/F9/G4/W3/Cq/L2/LL1",
        "the default block's statement tag"
    );
    assert!(
        f.local_lookups(),
        "KECCAK_RND's byte lookups argued per group"
    );

    // The BLAKE3 base's process cells: the verifier refuses a process off
    // these values (`check_process_format`).
    assert_eq!(crate::block_whir::b3_base_cap_setting(None), Ok(8));
    assert_eq!(
        format!("{:?}", crate::block_whir::b3_base_final_setting(None)),
        "Ok(Vars(9))"
    );
    // `black_box`: the constant is what is pinned.
    assert!(
        std::hint::black_box(crate::block_whir::B3_BASE_LOCAL_DEFAULT),
        "local lookups on"
    );
    assert!(
        !std::hint::black_box(super::chunking::HASH_SPLIT_DEFAULT),
        "no LFM_HASH split"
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
    assert_eq!(format!("{LAST_WIRE_DEFAULT:?}"), "Dedup");
    assert_eq!(super::last_level::LAST_FILE_MAGIC, *b"LVLF");
    assert_eq!(super::last_level::LAST_FILE_VERSION, 1);
    assert_eq!(LAST_FILE_HEADER, 7);
    // Level 1 bound by evaluation: the file's version 4 (3 retired: the same
    // layout before the sampler's range test by division; 2 retired: before
    // the lean tail rule) and its points' caps,
    // the columns digest's tag and its two published words (256 bits).
    assert_eq!(DEFAULT_BLOCK_BINDING, Level1Binding::Evaluated);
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
    assert_eq!(BlockLevelsFile::MAGIC, *b"LVBLOCK2");
    assert_eq!(format!("{:?}", super::levels::LEVEL_RATE), "Two");
    assert_eq!(super::wlfm::WLFM_GROUP_POLYS, 4);
    assert_eq!(super::wlfm::WLFM_CHUNK_LOG, 22);

    // What a statement may state.
    assert_eq!(crate::block_whir::BLOCK_MAX_GROUPS, 1024);
    assert_eq!(crate::block_whir::BLOCK_MAX_TABLES, 1 << 16);
    assert_eq!(crate::block_whir::BLOCK_MAX_TABLE_VARS, 27);

    // The security target, and at production the base chain's round-0
    // queries and grind at its tallest stack.
    assert_eq!(crate::multilinear_prove::CHAIN_SECURITY_BITS, 128);
    if !crate::security_posture::TEST_POSTURE {
        let config = f.chain_config(&[(1, 27)]);
        assert_eq!((config.num_queries, config.grind.query), (229, 18));
    }

    // The levels' own chain, by name: every level's levers and the last
    // level's, as levers.
    let levers = [
        format!("{:?}", super::levels::level_levers(WlfmFamily::B3)),
        format!("{:?}", DEFAULT_BLOCK_LAST.levers(WlfmFamily::B3)),
    ];
    println!("DEFAULT LEVERS PIN: {levers:?}");
    // At production, the three chains of the default block at a 2^27 stack
    // (the base's, level 1's, the last level's under the base's round form):
    // each one's fold word, every round's query count, its grind and its cap.
    if !crate::security_posture::TEST_POSTURE {
        let shapes = [(1usize, 27usize)];
        let rounds = Some(3u8);
        let level = |levers: &super::wlfm::WlfmLevers| {
            super::wlfm::wlfm_config_levers(super::levels::LEVEL_RATE, levers, rounds, &shapes)
                .expect("a level's chain config")
        };
        let chains = [
            ("base", f.chain_config(&shapes)),
            (
                "level 1",
                level(&super::levels::level_levers(WlfmFamily::B3)),
            ),
            (
                "last level",
                level(&DEFAULT_BLOCK_LAST.levers(WlfmFamily::B3)),
            ),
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
                WlfmFamily::B3,
                DEFAULT_BLOCK_LAST,
                DEFAULT_BLOCK_BINDING == Level1Binding::Evaluated,
                index,
                is_last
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
const LEVEL_LEVERS: &str = "WlfmLevers { prep: Stacked, final_poly: Off, fold: None, first_fold: None, shrink: None, argue_bin: None, grind: None, family: B3 }";

/// Level 1's levers under the default block's binding, as `Debug` prints them.
const LEVEL_1_BOUND_LEVERS: &str = "WlfmLevers { prep: Digested, final_poly: Off, fold: None, \
     first_fold: None, shrink: None, argue_bin: None, grind: None, family: B3 }";

/// The last level's levers under the default block's binding.
const LAST_LEVEL_BOUND_LEVERS: &str = "WlfmLevers { prep: EvaluatedBound, final_poly: Vars(9), \
     fold: None, first_fold: Some(4), shrink: None, argue_bin: None, grind: None, family: B3 }";

/// [`DEFAULT_BLOCK_LAST`]'s levers under BLAKE3, as `Debug` prints them.
const LAST_LEVEL_LEVERS: &str = "WlfmLevers { prep: Evaluated, final_poly: Vars(9), fold: None, \
     first_fold: Some(4), shrink: None, argue_bin: None, grind: None, family: B3 }";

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
/// [`blake3_block_format`], the last level's format and encoding the file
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
            "verify_blake3_block_levels_file",
            &["verify_blake3_block_levels_file_as(elf, statement, file, DEFAULT_BLOCK_BINDING)"][..],
        ),
        (
            "verify_blake3_block_levels_file_as",
            &[
                "check_default_block_words()?;",
                "read_last_level_file(file, last_format)?",
                "read_last_level_file_with_points(file, last_format)?",
                "&blake3_block_format()?",
                "DEFAULT_BLOCK_FAMILY",
                "LevelStop::DEFAULT",
                "let last_format = block_last_level_format()?;",
                "CapMux::Packed",
            ][..],
        ),
        (
            "prove_blake3_block_levels",
            &["prove_blake3_block_levels_as(elf, input, DEFAULT_BLOCK_BINDING)"][..],
        ),
        (
            "prove_blake3_block_levels_as",
            &[
                "check_default_block_words()?;",
                "let format = blake3_block_format()?;",
                "check_process_format(DEFAULT_BLOCK_FAMILY, block_last_level_format()?)?;",
                "LevelStop::DEFAULT",
                "binding,",
            ][..],
        ),
        (
            "blake3_block_last_level_file",
            &["block_last_level_file(run, DEFAULT_BLOCK_BINDING)"][..],
        ),
        (
            "block_last_level_file",
            &[
                "last_level_file(last, last_format, LAST_WIRE_DEFAULT)",
                "last_level_file_with_points(last, points, last_format, LAST_WIRE_DEFAULT)",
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
        body(file, "of_run").contains("last_level: blake3_block_last_level_file(run)?"),
        "the file holds the default last level in the default encoding, at the default \
         binding's version"
    );
    let cli = include_str!("../../../bin/cli/src/main.rs");
    let prove = body(cli, "cmd_prove_block_levels");
    for call in [
        "check_default_block_words()?;",
        "prove_blake3_block_compression(&elf, &input, level, stream_wrap)",
        "BlockLevelsFile::of_compression(&run, level)?",
        "file.to_published_bytes(level)?",
    ] {
        assert!(prove.contains(call), "prove-block must contain `{call}`");
    }
    let verify = body(cli, "cmd_verify_block_levels");
    for call in [
        "check_default_block_words()?;",
        "BlockLevelsFile::from_published(&bytes, expected)?",
        "file.verify_compression(&elf, level)",
    ] {
        assert!(verify.contains(call), "verify-block must contain `{call}`");
    }
}

/// The default block refuses each format word it reads nowhere, by name,
/// and nothing else: every `LAMBDA_VM_ZF_*` word, the harness's block-format
/// words and the BLAKE3 base's group, round-form and ladder words; not the
/// words it refuses by value (the base's cap, final polynomial and local
/// lookups, the last level's, the hash split), nor the prover's scheduling
/// words. The CLI's test (`bin/cli/tests/default_block_words.rs`) runs both
/// commands under each word.
#[test]
fn the_default_block_refuses_the_format_words_it_does_not_read() {
    use super::levels::{default_block_refused_words, refused_default_block_word};
    assert_eq!(refused_default_block_word(|_| false), None);
    let words = default_block_refused_words();
    for knob in crate::zf_format::ENV_KNOBS {
        assert!(words.contains(&knob), "{knob}");
    }
    for word in [
        "LAMBDA_VM_WHIR_GROUP",
        "BLOCK_WHIR_MEMORY",
        "BLOCK_WHIR_PAGE_RUN",
        "BLOCK_WHIR_ARGUE_PACK",
        "LAMBDA_VM_WHIR_LEAF_QUERY",
        "LAMBDA_VM_WHIR_LEAF_DOUBLE_FROM",
        "LAMBDA_VM_B3_BASE_GROUP",
        "LAMBDA_VM_B3_BASE_ROUNDS",
        "LAMBDA_VM_B3_BASE_GKR",
    ] {
        let refusal = refused_default_block_word(|w| w == word).expect("refused");
        assert!(
            refusal.starts_with(word) && refusal.contains("the default block pins its format"),
            "{refusal}"
        );
    }
    for read in [
        "LAMBDA_VM_B3_BASE_CAP",
        "LAMBDA_VM_B3_BASE_FINAL",
        "LAMBDA_VM_B3_BASE_LOCAL",
        "LAMBDA_VM_LAST_LEVEL_EVALUATED",
        "LAMBDA_VM_LFM_HASH_SPLIT",
        "LAMBDA_VM_LFM_CAP_MUX",
        "LFM_WHIR_SHARE_INVERSE",
        "LAMBDA_VM_LEVELS_COLUMNS_TILED",
        "BLOCK_WHIR_ELF",
    ] {
        assert!(!words.contains(&read), "{read} is not refused by presence");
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
    let refused = super::levels::prove_blake3_block_levels(&[], &[])
        .err()
        .expect("refused in the shared test process");
    assert!(
        refused.contains("installs the process format")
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
    use super::levels::{DERIVATION_PANICS_FOR_TEST, verify_blake3_block_levels_file};
    let empty = super::wlfm::WlfmProof {
        proof: stark::multilinear_table::MultiProof {
            roots: Vec::new(),
            tables: Vec::new(),
            columns: Vec::new(),
            preprocessed: None,
        },
        argues: Vec::new(),
        prepared: Vec::new(),
        commit_ood: Vec::new(),
        public_words: Vec::new(),
    };
    // The default binding's version, so the version check does not refuse
    // first.
    let file = last_level_file_with_points(&empty, &[], DEFAULT_BLOCK_LAST, LAST_WIRE_DEFAULT)
        .expect("a file");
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
    };
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    DERIVATION_PANICS_FOR_TEST.with(|c| c.set(true));
    let panicked = verify_blake3_block_levels_file(&elf, statement.view(), &file);
    DERIVATION_PANICS_FOR_TEST.with(|c| c.set(false));
    let refused = panicked.expect_err("a panicking derivation is refused");
    assert!(
        refused.contains("the verifier's derivation panicked on this statement")
            && refused.contains("a test's derivation panic"),
        "{refused}"
    );
    let framed = verify_blake3_block_levels_file(&elf, statement.view(), &file)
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
pub(super) fn rta_blake3_config() -> super::whir_block_tree::WhirTreeConfig {
    use crate::zf_format::ZfFormat;
    let zf =
        super::levels::blake3_levels_zf(ZfFormat::from_env().expect("the environment's format"));
    zf.check_leaves().expect("leaves");
    zf.check_trees().expect("trees");
    ZfFormat::install(zf).expect("install the format");
    let mut cfg = super::whir_block_tree::WhirTreeConfig::from_env_for_levels(WlfmFamily::B3)
        .unwrap_or_else(|e| panic!("{e}"));
    cfg.format.group = multilinear::whir_chain::GroupFold::Indexed;
    assert_eq!(cfg.format.zf.base, BaseFormat::B3_WHIR);
    cfg
}

/// ★ The timing harness proves the CLI's format: in a process with no format
/// word set, the harness's BLAKE3 format ([`rta_blake3_config`]) is
/// [`blake3_block_format`] field for field, under the same base options,
/// last level, cap check and share form the default prover requires. So a
/// harness timing and a `prove-block` run prove the same bytes' format, and
/// the two cannot drift apart silently.
#[test]
fn the_timing_harness_proves_the_default_format() {
    let (ok, stdout, stderr) = child(
        "lfm::default_block_tests::the_timing_harness_format_in_its_own_process",
        &[("DEFAULT_BLOCK_CHILD", "harness".to_string())],
    );
    assert!(ok, "the harness's format child:\n{stdout}\n{stderr}");
}

#[cfg(all(feature = "cuda", feature = "test-security"))]
#[test]
#[ignore = "card: proves the default block with each measurement rate"]
fn the_default_block_refuses_mismatched_last_level_rate_or_shrink() {
    use super::last_level::{LAST_LEVEL_BLOWUP_ENV, LAST_LEVEL_SHRINK_ENV};

    const CHILD: &str = "lfm::default_block_tests::last_level_rate_and_shrink_child";
    let dir = std::env::temp_dir().join(format!("last-level-knobs-{}", std::process::id()));
    std::fs::create_dir(&dir).expect("proof directory");
    for (rate, code, other_rate) in [("4", 55, "8"), ("8", 31, "4")] {
        let file = dir.join(rate).display().to_string();
        for (mode, selected_rate, shrink) in [
            ("prove", Some(rate), Some("2")),
            ("accept", Some(rate), Some("2")),
            ("refuse", None, None),
            ("refuse", Some(other_rate), Some("2")),
            ("refuse", Some(rate), Some("3")),
        ] {
            let mut env = vec![
                ("DEFAULT_BLOCK_CHILD", mode.to_string()),
                ("LAST_LEVEL_TEST_FILE", file.clone()),
                ("LAST_LEVEL_TEST_CODE", code.to_string()),
            ];
            if let Some(rate) = selected_rate {
                env.push((LAST_LEVEL_BLOWUP_ENV, rate.to_string()));
            }
            if let Some(shrink) = shrink {
                env.push((LAST_LEVEL_SHRINK_ENV, shrink.to_string()));
            }
            let (ok, stdout, stderr) = child(CHILD, &env);
            assert!(
                ok,
                "{mode} {selected_rate:?} {shrink:?}:\n{stdout}\n{stderr}"
            );
            for line in stdout
                .lines()
                .filter(|line| line.starts_with("LAST LEVEL KNOBS"))
            {
                println!("{line}");
            }
        }
    }
    for rate in ["4", "8"] {
        std::fs::remove_file(dir.join(rate)).expect("remove the test proof");
    }
    std::fs::remove_dir(dir).expect("remove the empty test directory");
}

#[cfg(all(feature = "cuda", feature = "test-security"))]
#[test]
#[ignore = "run by the_default_block_refuses_mismatched_last_level_rate_or_shrink"]
fn last_level_rate_and_shrink_child() {
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    let path = std::env::var_os("LAST_LEVEL_TEST_FILE").expect("test proof path");
    let mode = std::env::var("DEFAULT_BLOCK_CHILD").expect("test mode");
    let code: u8 = std::env::var("LAST_LEVEL_TEST_CODE")
        .expect("test format code")
        .parse()
        .expect("numeric format code");
    if mode == "prove" {
        let run = super::levels::prove_blake3_block_levels(&elf, &[]).expect("prove");
        let file = BlockLevelsFile::of_run(&run).expect("build the file");
        assert_eq!(&file.last_level[..5], b"LVLF\x04");
        assert_eq!(file.last_level[5], code);
        std::fs::write(path, file.to_bytes().expect("encode the file")).expect("write the file");
        println!("LAST LEVEL KNOBS wrote format {code}");
        return;
    }
    let bytes = std::fs::read(path).expect("read the file");
    let mut file = BlockLevelsFile::from_bytes(&bytes).expect("decode the outer file");
    if mode == "accept" {
        file.verify(&elf).expect("matching verifier");
        println!("LAST LEVEL KNOBS accepted format {code}");
        return;
    }
    assert_eq!(mode, "refuse");
    let err = file.verify(&elf).expect_err("wrong verifier");
    assert!(
        err.contains(&format!("proof is in format {code} (")),
        "{err}"
    );
    assert!(err.contains("this verifier checks format "), "{err}");
    file.last_level.truncate(LAST_FILE_HEADER);
    assert_eq!(file.verify(&elf).expect_err("header only"), err);
    println!("LAST LEVEL KNOBS refused {err}");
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
    let cli = blake3_block_format().expect("the default format");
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
    assert_eq!(
        super::last_level::last_level(WlfmFamily::B3),
        Ok(DEFAULT_BLOCK_LAST)
    );
    assert_eq!(super::last_level::last_wire(), Ok(LAST_WIRE_DEFAULT));
    assert_eq!(
        super::merkle_cap::cap_mux(),
        super::merkle_cap::CapMux::Packed
    );
    assert!(super::whir_block::share_inverse());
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
/// proved by [`super::levels::prove_blake3_block_levels`], written as
/// `prove-block` writes it and read as `verify-block` reads it
/// ([`BlockLevelsFile`]), is accepted by
/// [`super::levels::verify_blake3_block_levels_file`]; then, sharing that one
/// proof:
/// - one value of the last level's proof changed (a public word, a root's
///   byte) and its bytes re-encoded, and one byte of its body flipped;
/// - the last level's header: its magic, versions 0, 1, 2, 3 and 5, format 6,
///   encoding 3, a
///   trailing byte, every truncation of the header; the outer file's magic
///   and a truncated archive;
/// - each statement field: an output byte, a height, a count, two groups
///   swapped, the private input's page count, a page range, a word count, a
///   non-zero fused pair, and 1,025 groups.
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

/// Run by [`the_default_block_entry_accepts_its_own_file_and_refuses_every_tamper`].
#[cfg(feature = "test-security")]
#[test]
#[ignore = "run in a process of its own by the_default_block_entry_accepts_its_own_file_and_refuses_every_tamper"]
fn the_default_block_entry_in_its_own_process() {
    use super::last_level::read_last_level_file_with_points;
    use crate::tables::types::{FE, FEE};
    assert_eq!(
        std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
        Ok("accept"),
        "run by its parent"
    );
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    let run = super::levels::prove_blake3_block_levels(&elf, &[])
        .unwrap_or_else(|e| panic!("the default prover proves {ACCEPT_GUEST}: {e}"));
    let bytes = BlockLevelsFile::of_run(&run)
        .and_then(|f| f.to_bytes())
        .expect("the CLI's file");
    let file = BlockLevelsFile::from_bytes(&bytes).expect("the CLI reads its own file");
    file.verify(&elf)
        .expect("the default verifier accepts the honest file");
    assert_eq!(
        file.statement.public_output, run.base_proof.public_output,
        "the file claims the block's output"
    );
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
    let other = super::levels::prove_blake3_block_levels(&other_elf, &[])
        .and_then(|run| BlockLevelsFile::of_run(&run))
        .unwrap_or_else(|e| panic!("the default prover proves {SECOND_GUEST}: {e}"));
    other
        .verify(&other_elf)
        .expect("the default verifier accepts the second block");

    // The last level's proof and level 1's points (a version-4 file: level 1
    // bound by evaluation), decoded, one value changed, re-encoded.
    let (proof, points) = read_last_level_file_with_points(&file.last_level, DEFAULT_BLOCK_LAST)
        .expect("the honest proof");
    let with = |p: &super::wlfm::WlfmProof,
                points: &[Vec<FEE>],
                wire: super::wire::WireFormat|
     -> BlockLevelsFile {
        BlockLevelsFile {
            last_level: last_level_file_with_points(p, points, DEFAULT_BLOCK_LAST, wire)
                .expect("re-encode"),
            ..file.clone()
        }
    };
    let reencoded = |edit: &dyn Fn(&mut super::wlfm::WlfmProof)| -> BlockLevelsFile {
        let mut p = proof.clone();
        edit(&mut p);
        with(&p, &points, LAST_WIRE_DEFAULT)
    };
    let repointed = |edit: &dyn Fn(&mut Vec<Vec<FEE>>)| -> BlockLevelsFile {
        let mut q = points.clone();
        edit(&mut q);
        with(&proof, &q, LAST_WIRE_DEFAULT)
    };
    let in_wire = |wire: super::wire::WireFormat| with(&proof, &points, wire);
    // Each row: what changed, the verdict, and the one text that names the
    // check that owns it (or ACCEPTED).
    let v = |f: &BlockLevelsFile| verdict(f.verify(&elf));
    // The points' bytes after the header: a u32 count, then a byte and 24
    // bytes a coordinate a point; the proof's body after them.
    let points_len = 4 + points.iter().map(|p| 1 + 24 * p.len()).sum::<usize>();
    let body = file.last_level.len() - LAST_FILE_HEADER - points_len;
    let top = proof.public_words.len() - super::wlfm_leg::DIGEST_PUBLIC_WORDS;
    let heights: Vec<usize> = points.iter().map(Vec::len).collect();
    let pairs = || (0..points.len()).flat_map(|a| (a + 1..points.len()).map(move |b| (a, b)));
    // Tables of one height share their reduced point here, so any reorder
    // that moves a value puts a point on a table of another height.
    let shared = pairs()
        .filter(|&(a, b)| heights[a] == heights[b])
        .all(|(a, b)| points[a] == points[b]);
    println!(
        "DEFAULT BLOCK POINTS: {} points · {} coordinates · tables of one height share their \
         point: {shared}",
        points.len(),
        heights.iter().sum::<usize>()
    );
    let (a, b) = pairs()
        .find(|&(a, b)| points[a] != points[b])
        .expect("two level-1 tables at different points");
    let swap_owner = if heights[a] == heights[b] {
        DIGEST_DIFFERS
    } else {
        HEIGHT_DIFFERS
    };
    let (taller, _) = pairs()
        .find(|&(a, b)| heights[a] != heights[b])
        .expect("two level-1 tables of different heights");
    let mut cases: Vec<(&str, String, &str)> = vec![
        // The proof's values.
        (
            "a public word",
            v(&reencoded(&|p| p.public_words[0].1[0] += FE::one())),
            DOES_NOT_VERIFY,
        ),
        (
            "a root's byte",
            v(&reencoded(&|p| p.proof.roots[0][0] ^= 1)),
            DOES_NOT_VERIFY,
        ),
        (
            "a commit-time answer",
            v(&reencoded(&|p| {
                p.commit_ood[0] += crate::tables::types::FEE::one()
            })),
            DOES_NOT_VERIFY,
        ),
        (
            "the body's middle byte flipped",
            v(&with_last_level(&file, |b| {
                b[LAST_FILE_HEADER + points_len + body / 2] ^= 0x10
            })),
            LAST_LEVEL,
        ),
        // The body's last bytes are the last public word: the columns
        // digest's, which the host's comparison reads first.
        (
            "the body's last byte flipped",
            v(&with_last_level(&file, |b| {
                let at = b.len() - 1;
                b[at] ^= 0x10
            })),
            DIGEST_DIFFERS,
        ),
        // The same proof in each encoding: the file picks its encoding.
        (
            "the proof re-encoded as rkyv",
            v(&in_wire(super::wire::WireFormat::Rkyv)),
            "ACCEPTED",
        ),
        (
            "the proof re-encoded as compact",
            v(&in_wire(super::wire::WireFormat::Compact)),
            "ACCEPTED",
        ),
        // The last level's header and encoding.
        (
            "the header's magic",
            v(&with_last_level(&file, |b| b[0] ^= 1)),
            "not a last-level file: no LVLF header",
        ),
        (
            "version 0",
            v(&with_last_level(&file, |b| b[4] = 0)),
            "last-level file version 0, this verifier reads 4",
        ),
        (
            "version 1",
            v(&with_last_level(&file, |b| b[4] = 1)),
            "last-level file version 1, this verifier reads 4",
        ),
        (
            "version 2",
            v(&with_last_level(&file, |b| b[4] = 2)),
            "last-level file version 2, this verifier reads 4 (version 2: level 1's points, \
             its lean tables cut before the tail rule (retired)",
        ),
        (
            "version 3",
            v(&with_last_level(&file, |b| b[4] = 3)),
            "last-level file version 3, this verifier reads 4 (version 3: level 1's points, \
             the levels' sampler testing a candidate's range on 32-bit decompositions (retired)",
        ),
        (
            "version 5",
            v(&with_last_level(&file, |b| b[4] = 5)),
            "last-level file version 5, this verifier reads 4",
        ),
        (
            "format 6",
            v(&with_last_level(&file, |b| b[5] = 6)),
            "the last-level file's proof is in format 6",
        ),
        (
            "encoding 3",
            v(&with_last_level(&file, |b| b[6] = 3)),
            "the last-level file's encoding 3 is unknown",
        ),
        (
            "the compact code over the dedup body",
            v(&with_last_level(&file, |b| b[6] = 1)),
            DECODER,
        ),
        (
            "the rkyv code over the dedup body",
            v(&with_last_level(&file, |b| b[6] = 0)),
            "the last level's archive:",
        ),
        (
            "a trailing byte after the dedup body",
            v(&with_last_level(&file, |b| b.push(0))),
            "1 trailing bytes",
        ),
        (
            "the body cut in half",
            v(&with_last_level(&file, |b| {
                b.truncate(LAST_FILE_HEADER + points_len + body / 2)
            })),
            TRUNCATED,
        ),
        // Level 1's points and the columns digest, each refused by the check
        // that owns it: the points' reader (bytes), the binding check's shape
        // test (count, height: before anything is evaluated), the host's
        // comparison (a value moved), or the last level's own words.
        (
            "a point's coordinate changed",
            v(&repointed(&|q| q[0][0] += FEE::one())),
            DIGEST_DIFFERS,
        ),
        (
            "two tables' points swapped",
            v(&repointed(&|q| q.swap(a, b))),
            swap_owner,
        ),
        (
            "the points in reverse order",
            v(&repointed(&|q| q.reverse())),
            HEIGHT_DIFFERS,
        ),
        (
            "one table's point repeated for every table",
            v(&repointed(&|q| {
                let first = q[taller].clone();
                q.iter_mut().for_each(|p| *p = first.clone());
            })),
            HEIGHT_DIFFERS,
        ),
        (
            "a point left out",
            v(&repointed(&|q| {
                q.pop();
            })),
            COUNT_DIFFERS,
        ),
        (
            "a point for a table with no instruction columns",
            v(&repointed(&|q| q.push(q[0].clone()))),
            COUNT_DIFFERS,
        ),
        (
            "a coordinate added",
            v(&repointed(&|q| q[0].push(FEE::one()))),
            HEIGHT_DIFFERS,
        ),
        (
            "a coordinate at the modulus",
            v(&with_last_level(&file, |b| {
                let at = LAST_FILE_HEADER + 5;
                b[at..at + 8].copy_from_slice(&0xFFFF_FFFF_0000_0001u64.to_le_bytes());
            })),
            "at or above the modulus",
        ),
        (
            "a point count above the cap",
            v(&with_last_level(&file, |b| {
                b[LAST_FILE_HEADER..LAST_FILE_HEADER + 4].copy_from_slice(&u32::MAX.to_le_bytes())
            })),
            "more than any level 1 has",
        ),
        (
            "the points cut short",
            v(&with_last_level(&file, |b| {
                b.truncate(LAST_FILE_HEADER + 5 + 24)
            })),
            "cut short",
        ),
        (
            "a digest word changed",
            v(&reencoded(&|p| p.public_words[top].1[0] += FE::one())),
            DIGEST_DIFFERS,
        ),
        (
            "the digest's words cut",
            v(&reencoded(&|p| p.public_words.truncate(top))),
            "the last level publishes",
        ),
    ];
    for cut in 0..LAST_FILE_HEADER {
        cases.push((
            "the header truncated",
            v(&with_last_level(&file, |b| b.truncate(cut))),
            "not a last-level file: shorter than its header",
        ));
    }
    // Each statement field. Group 0 holds at least two tables and the block
    // states a page range, so every row below runs; a test-sized block is
    // one group at the default format, so two groups cannot be swapped.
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
        1,
        "one group at the default format: the group partition rows stand for a swap"
    );
    let tables = file.statement.table_num_vars.len() as u32;
    cases.extend([
        // The output moves the block's id, so level 1's identity: the host's
        // comparison, which runs before the last level's check, refuses it.
        (
            "an output byte",
            v(&with_statement(&file, |s| s.public_output[0] ^= 1)),
            DIGEST_DIFFERS,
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
        // A partition moves level 1's program, so its columns (the host's
        // comparison) or its table set (the points' count).
        (
            "a group's first two tables swapped",
            v(&with_statement(&file, |s| s.groups[0].swap(0, 1))),
            DIGEST_DIFFERS,
        ),
        (
            "a group cut in two",
            v(&with_statement(&file, |s| {
                let group = s.groups.remove(0);
                let (a, b) = group.split_at(group.len() / 2);
                s.groups.insert(0, b.to_vec());
                s.groups.insert(0, a.to_vec());
            })),
            COUNT_DIFFERS,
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
            "states 2^28 rows — a block table takes at most 2^27",
        ),
        (
            "a count of u32::MAX",
            v(&with_statement(&file, |s| {
                s.table_counts.cpu = u32::MAX as usize
            })),
            "the statement's counts imply 4294967304 tables besides its pages",
        ),
        // The public claim is the ELF: another program's ELF, and a
        // statement and a last level swapped between two blocks.
        (
            "another ELF",
            verdict(file.verify(&other_elf)),
            "its prepared columns are",
        ),
        (
            "this statement with the other block's last level",
            v(&BlockLevelsFile {
                last_level: other.last_level.clone(),
                ..file.clone()
            }),
            "the last level publishes",
        ),
        (
            "the other block's statement with this last level",
            verdict(
                BlockLevelsFile {
                    last_level: file.last_level.clone(),
                    ..other.clone()
                }
                .verify(&other_elf),
            ),
            "the last level publishes",
        ),
    ]);
    // The outer file: its magic, a truncated archive, a byte after it and
    // sixteen before it (rkyv reads its root from the buffer's end).
    let outer = |b: &[u8]| match BlockLevelsFile::from_bytes(b) {
        Ok(f) => verdict(f.verify(&elf)),
        Err(e) => format!("REFUSED: {e}"),
    };
    let mut magic = file.clone();
    magic.magic[7] ^= 1;
    let mut trailing = bytes.clone();
    trailing.push(0);
    let mut prefixed = vec![0u8; 16];
    prefixed.extend_from_slice(&bytes);
    cases.extend([
        (
            "the outer magic",
            outer(&magic.to_bytes().expect("bytes")),
            "the block proof has no BLAKE3 levels file header",
        ),
        (
            "the outer archive truncated",
            outer(&bytes[..bytes.len() - 1]),
            "Failed to read the block proof",
        ),
        (
            "a byte after the outer archive",
            outer(&trailing),
            "Failed to read the block proof",
        ),
        // rkyv reads the archive's root from the buffer's end, so bytes in
        // front of it are bytes no pointer reaches: the file has no
        // canonical encoding (a format tag and one encoding are open work),
        // and these sixteen are accepted.
        (
            "sixteen bytes before the outer archive",
            outer(&prefixed),
            "ACCEPTED",
        ),
    ]);
    let mut wrong = Vec::new();
    for (what, got, expected) in &cases {
        println!("DEFAULT BLOCK TAMPER {what}: {got}");
        let matched = if *expected == "ACCEPTED" {
            got == "ACCEPTED"
        } else if *expected == TRUNCATED {
            // Where half the body ends falls on the proof's bytes, which move
            // with the guest's build: inside a field (the bytes end) or right
            // after a length that claims more elements than bytes are left.
            got.starts_with("REFUSED")
                && (got.contains("the encoding ends at byte")
                    || (got.contains(" elements in ") && got.contains(" bytes")))
        } else if *expected == LAST_LEVEL {
            // A raw byte of the body: what it is (a value, a sibling, a
            // length, a reference into the dedup table) falls on the proof's
            // bytes, which move with the program and with the grind's nonces.
            // Its owner is the last level's own reading: the decoder or the
            // last proof's check, before the statement's frame and the digest.
            got.starts_with("REFUSED")
                && !got.contains("statement:")
                && !got.contains(DIGEST_DIFFERS)
        } else if *expected == DECODER {
            // The decoder's message names the field the misread bytes broke,
            // which moves with the proof's bytes: the owner is that it
            // refused before the statement's frame and the proof's check.
            got.starts_with("REFUSED")
                && !got.contains(DOES_NOT_VERIFY)
                && !got.contains("statement:")
                && !got.contains(DIGEST_DIFFERS)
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

/// A tamper row's owner when the last level's decoder refuses bytes read
/// under another encoding: the decoder, whatever field its message names.
#[cfg(feature = "test-security")]
const DECODER: &str = "the decoder";

/// A tamper row's owner when one raw byte of the last level's body is
/// changed: the last level's own reading, its decoder or the last proof's
/// check, whichever the byte's field meets.
#[cfg(feature = "test-security")]
const LAST_LEVEL: &str = "the last level's decoder or its check";

/// A tamper row's owner when the last level's body is cut short: the
/// decoder's refusal of a body that ends early, by either of its two texts
/// (the bytes end inside a field, or a length claims more elements than
/// bytes are left), whichever the cut meets first.
#[cfg(feature = "test-security")]
const TRUNCATED: &str = "the decoder, at a body cut short";

/// The second block the accept test proves, for the swaps between two
/// blocks.
#[cfg(feature = "test-security")]
const SECOND_GUEST: &str = "basic_program";

// ======================= one constant moved by the prover ===================

/// What the default verifier must say: the refusal's text holds one of these.
const DOES_NOT_VERIFY: &str = "the last level does not verify";

/// The host's comparison of level 1's columns at the file's points with the
/// digest the last level published ([`super::wlfm::check_digested`]).
const DIGEST_DIFFERS: &str = "the published columns digest differs";

/// The binding check's count of the file's points against level 1's tables
/// with instruction columns.
const COUNT_DIFFERS: &str = "points for level 1's";

/// The last proof's check refusing at the host's evaluation of the last
/// level's own instruction columns (`check_preprocessed`).
const LAST_COLUMNS_DIFFER: &str = "a proof made in another is refused): PreprocessedMismatch";

/// The last proof's check refusing at the argue's GKR layers.
const LAST_ARGUE_DIFFERS: &str = "a proof made in another is refused): LayerRelationMismatch";

/// The binding check's length of a point against its table's height.
const HEIGHT_DIFFERS: &str = "coordinates; the table is";

/// The host's check of level 1 against the file's statement
/// (`wlfm::check_digested`), by whichever of its three comparisons first
/// sees a moved level 1: the count of points, a point's length, the digest.
/// For a row on a guest whose trace moves with its build (its bytes depend
/// on the directory it was compiled in): the same constant then changes
/// level 1's table count on one build, a height or only its columns on
/// another, so the row pins the check, not the comparison.
const LEVEL1_HOST_CHECK: &[&str] = &[COUNT_DIFFERS, HEIGHT_DIFFERS, DIGEST_DIFFERS];

/// The statement's own check of its table count against its heights, with
/// no count named (they are the guest's).
const STATEMENT_COUNTS_DIFFER: &str = "InvalidTableCounts(\"the statement implies ";

/// What a prover moves off the default block: its format, the chain's stop,
/// the last level's format (written in the file under its own code, and a
/// second file with the default's code forged), and the levels' rate.
#[derive(Clone, Copy)]
struct Change {
    format: BlockFormat,
    stop: LevelStop,
    last: LastLevel,
    level_rate_four: bool,
    /// How level 1's columns are bound; its file is written in that
    /// binding's version.
    binding: Level1Binding,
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
    /// The last-level file's version byte written in place of the binding's
    /// (`None`: the binding's own, which the child asserts).
    file_version: Option<u8>,
}

impl Change {
    fn none() -> Self {
        Self {
            format: blake3_block_format().expect("the default format"),
            stop: LevelStop::DEFAULT,
            last: DEFAULT_BLOCK_LAST,
            level_rate_four: false,
            binding: DEFAULT_BLOCK_BINDING,
            forge_level: None,
            digest_fault: super::wlfm_leg::faults::DigestFault::None,
            fault_level1_columns: false,
            tail_log: None,
            file_version: None,
        }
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

/// What the default verifier must do with a mutant's file.
#[derive(Clone, Copy, Debug)]
enum Expect {
    /// Refused, its text holding one of these.
    Refused(&'static [&'static str]),
    /// Accepted: the constant is inert at this format, for the reason given
    /// (a named survivor).
    Inert(&'static str),
    /// Refused at production as [`Expect::Refused`]; inert at the test
    /// posture, for the reason given.
    RefusedAtProduction(&'static [&'static str], &'static str),
    /// Not a proof the prover makes: it refuses the change, its text holding
    /// one of these (the constant cannot move alone).
    ProverRefuses(&'static [&'static str]),
    /// Refused as [`Expect::Refused`], and accepted with the host's check of
    /// level 1's columns left out (`levels::test_hooks::skip_digested_check`):
    /// that check, and nothing else, refuses it.
    RefusedByTheDigestCheck(&'static [&'static str]),
    /// Refused as [`Expect::Refused`] with the first texts, and with the
    /// host's check of level 1's columns left out refused again, its text
    /// holding one of the second: two checks refuse it, each on its own.
    RefusedWithAndWithoutTheDigestCheck(&'static [&'static str], &'static [&'static str]),
    /// A tail row: refused by the owner of the levels its child measured
    /// moving (`TAIL_MOVES`): level 1 moving, the points' count (a different
    /// cut never ties on a level's table count, and every lean table has
    /// fixed columns); level 2 alone, the last proof's check (whichever of
    /// its shape checks comes first). No measured line: never matched.
    RefusedByTheMovedLevels,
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

const FRAME_WORDS: &[&str] = &["the word memory format states no", "fused"];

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
/// Rows: 1 memory and registers, 2 round form, 3 blowup, 4 leaf order and
/// round-0 trees, 5 fold schedule, 6 stack cap, 7 grind, 8 the BLAKE3 base's
/// cap and final polynomial, 9 group size, 10 the argue's ladder, packing and
/// bins, 11 KECCAK_RND's form, 12 ECDAS's form, 13 page runs, 14 leaf query,
/// share form, cap check and hash split, 15 chain stop, 16 the last level's
/// levers, 17 the levels' rate, 18 the WHIR format's STARK fields and the
/// prepared tables, 19 level 1's binding (its version, and under it a level
/// forged, the leg's digest faulted, or the prover's own level-1 columns),
/// 20 the lean tables' tail rule.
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
        name: "memory-split",
        row: 1,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.memory = crate::tables::fused_memory::MemoryFormat::Split,
        expect: Expect::Refused(FRAME_WORDS),
    },
    Mutant {
        name: "memory-fused",
        row: 1,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.memory = crate::tables::fused_memory::MemoryFormat::Fused,
        expect: Expect::Refused(FRAME_WORDS),
    },
    Mutant {
        name: "rounds-fri",
        row: 2,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.b3_rounds = crate::block_whir::B3Rounds::Fri,
        expect: Expect::Refused(&[COUNT_DIFFERS]),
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
        expect: Expect::Refused(&[COUNT_DIFFERS]),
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
        expect: Expect::Refused(&[HEIGHT_DIFFERS]),
    },
    Mutant {
        name: "blowup-4",
        row: 3,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_blowup = 4,
        expect: Expect::Refused(&[HEIGHT_DIFFERS]),
    },
    // A base format whose level 1 keeps the honest shape (the rows marked
    // `RefusedWithAndWithoutTheDigestCheck`: leaf order, round-0 trees, the
    // base's cap, the group size): refused first by the host's comparison of
    // level 1's columns, and with that comparison left out by the last
    // proof's check, at the argue's GKR layers (the prover's level 2 is not
    // the one the verifier derives). The share form keeps level 2 too: the comparison alone
    // refuses it (`share-division`).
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
        expect: Expect::RefusedWithAndWithoutTheDigestCheck(
            &[DIGEST_DIFFERS],
            &[LAST_ARGUE_DIFFERS],
        ),
    },
    Mutant {
        name: "trees-each",
        row: 4,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_trees = crate::zf_format::Round0Trees::Each,
        expect: Expect::RefusedWithAndWithoutTheDigestCheck(
            &[DIGEST_DIFFERS],
            &[LAST_ARGUE_DIFFERS],
        ),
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
        expect: Expect::Refused(&[HEIGHT_DIFFERS]),
    },
    Mutant {
        name: "folds-uniform",
        row: 5,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_folds = multilinear::whir_chain::WhirFolds::Uniform,
        expect: Expect::Refused(&[COUNT_DIFFERS]),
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
        expect: Expect::Refused(&[DIGEST_DIFFERS]),
    },
    Mutant {
        name: "grind-bits-20",
        row: 7,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.whir_grind_bits = 20,
        // At production a 20-bit grind moves level 1's tables: the points'
        // count refuses it first.
        expect: Expect::RefusedAtProduction(
            &[COUNT_DIFFERS],
            "the test posture grinds at most 8 bits whatever the format says, so 18 and 20 \
             give one chain",
        ),
    },
    Mutant {
        name: "base-cap-7",
        row: 8,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[("LAMBDA_VM_B3_BASE_CAP", "7")],
        change: |_| {},
        expect: Expect::RefusedWithAndWithoutTheDigestCheck(
            &[DIGEST_DIFFERS],
            &[LAST_ARGUE_DIFFERS],
        ),
    },
    Mutant {
        name: "base-final-off",
        row: 8,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[("LAMBDA_VM_B3_BASE_FINAL", "off")],
        change: |_| {},
        expect: Expect::Refused(&[DIGEST_DIFFERS]),
    },
    Mutant {
        name: "group-3",
        row: 9,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.group_polys = 3,
        expect: Expect::RefusedWithAndWithoutTheDigestCheck(
            &[DIGEST_DIFFERS],
            &[LAST_ARGUE_DIFFERS],
        ),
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
        expect: Expect::Refused(&[COUNT_DIFFERS]),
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
        expect: Expect::Refused(LEVEL1_HOST_CHECK),
    },
    Mutant {
        name: "bins-25-1m",
        row: 10,
        guest: BIG_GUEST,
        input: Input::None,
        env: &[],
        change: bins_25,
        expect: Expect::Refused(LEVEL1_HOST_CHECK),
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
        expect: Expect::Refused(LEVEL1_HOST_CHECK),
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
            "the lean check differs from v1 on 4-ary trees and outside the round form only \
             (`ChainShape::tail_round`, `round0_packed`, `paths_rotated`): the default base's \
             trees are binary and its chains take the round form",
        ),
    },
    // The share's division form with its inverse off leaves the share free: a
    // level-1 program of the honest shape that checks less. Its level 1's
    // identity and its level 2 are the honest ones, so the host's comparison
    // of level 1's columns is all that refuses it.
    Mutant {
        name: "share-division",
        row: 14,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[("LFM_WHIR_SHARE_INVERSE", "0")],
        change: |_| {},
        expect: Expect::RefusedByTheDigestCheck(&[DIGEST_DIFFERS]),
    },
    Mutant {
        name: "cap-plain",
        row: 14,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[("LAMBDA_VM_LFM_CAP_MUX", "plain")],
        change: |_| {},
        expect: Expect::Refused(&[COUNT_DIFFERS]),
    },
    Mutant {
        name: "cap-indexed",
        row: 14,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[("LAMBDA_VM_LFM_CAP_MUX", "indexed")],
        change: |_| {},
        expect: Expect::Refused(&[COUNT_DIFFERS]),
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
        expect: Expect::Refused(&["is in format 0"]),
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
        expect: Expect::Refused(&["is in format 1"]),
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
        expect: Expect::Refused(&["is in format 2"]),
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
        expect: Expect::Refused(&["is in format 4"]),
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
        name: "registers-tokens32",
        row: 1,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.registers = crate::tables::register::RegisterFormat::Tokens32,
        expect: Expect::ProverRefuses(&["the word memory format needs the in-row register format"]),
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
        expect: Expect::Refused(LEVEL1_HOST_CHECK),
    },
    Mutant {
        name: "group-per-poly",
        row: 9,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.group = multilinear::whir_chain::GroupFold::PerPoly,
        expect: Expect::RefusedWithAndWithoutTheDigestCheck(
            &[DIGEST_DIFFERS],
            &[LAST_ARGUE_DIFFERS],
        ),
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
        expect: Expect::ProverRefuses(&["the merged LFM tables have no one-row layout"]),
    },
    Mutant {
        name: "zf-lfm-merge-off",
        row: 18,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.zf.lfm_merge = false,
        expect: Expect::Inert(
            "the LFM proofs' merged chips: the default block's levels are W-LFM proofs, whose \
             AIR set does not read it",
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
        expect: Expect::ProverRefuses(&["ArgueFormatMismatch"]),
    },
    Mutant {
        name: "hash-split-on",
        row: 14,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[("LAMBDA_VM_LFM_HASH_SPLIT", "1")],
        change: |_| {},
        expect: Expect::Inert(
            "a lean BLAKE3 level program has no hash row for the split to cut; the verifier \
             refuses the word in its own process",
        ),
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
        expect: Expect::Refused(LEVEL1_HOST_CHECK),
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
        name: "level1-prepared",
        row: 19,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.binding = Level1Binding::Prepared,
        expect: Expect::Refused(&["last-level file version 1, this verifier reads 4"]),
    },
    Mutant {
        name: "level1-forged",
        row: 19,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.forge_level = Some(1),
        expect: Expect::RefusedByTheDigestCheck(&[DIGEST_DIFFERS]),
    },
    Mutant {
        name: "memw-a-lt",
        row: 0,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| {
            c.format.memw_aligned = crate::tables::memw_aligned::MemwAlignedOrder::Lt;
        },
        expect: Expect::Inert("the word memory format has no MEMW_A table"),
    },
    Mutant {
        name: "leaf-scale-fixed",
        row: 0,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.format.leaf_scale = super::whir_block::LeafScale::Fixed,
        expect: Expect::Inert("one leaf: the leaf scale partitions nothing"),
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
    // and two over, each file in today's version (3), so only its cut
    // differs. The child measures, from the level programs' own row counts,
    // the levels whose cut moves (each family printed) and refuses to hand
    // over a vacuous row (no level moves: an honest file); the owner follows
    // from them (`Expect::RefusedByTheMovedLevels`), so no row depends on
    // the counts of one build of the guest. On the reference guest (level 1:
    // 26,628 round rows, 3,804 heads, 9,881 selects) levels 1 and 2 move at
    // 0, 11 and 14 (the points' count refuses) and level 2 alone at 13 (no
    // level-1 family in 4,097..=8,191 mod 2^13: the last proof's check).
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
    // A file as a prover before the tail rule writes it: the greedy cut in
    // the retired version 2, refused by name before anything is derived.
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
        expect: Expect::Refused(&["last-level file version 2, this verifier reads 4"]),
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
    // digest: refused by the host's check of level 1's columns, and with that
    // check left out by the last proof's check (the verifier's level 2 is
    // the honest leg, not the prover's): two barriers, each on its own.
    Mutant {
        name: "leg-omits-a-column",
        row: 19,
        guest: ACCEPT_GUEST,
        input: Input::None,
        env: &[],
        change: |c| c.digest_fault = super::wlfm_leg::faults::DigestFault::OmitColumn(1),
        expect: Expect::RefusedWithAndWithoutTheDigestCheck(
            &[DIGEST_DIFFERS],
            &[LAST_COLUMNS_DIFFER],
        ),
    },
];

/// ★ Box tier: a proof made with ONE constant of the default block changed in
/// the prover alone is refused by the default verifier, with the refusal's
/// text asserted; a control per guest (no change) is accepted, and the named
/// survivors (inert at this format) are accepted. Each mutant is proved in a
/// process of its own, under its environment (the process cells: the BLAKE3
/// base's cap and final polynomial, the share form, the cap check), its
/// format installed as the CLI does, its file written as the CLI writes it;
/// this process, every format word unset, verifies each file through
/// [`BlockLevelsFile`]. A last-level mutant's file is refused by its header's
/// code, and the same proof under the default's code forged is refused by
/// the proof's check. A change the prover refuses is asserted refused there,
/// by its text. `DEFAULT_BLOCK_MUTANTS=a,b` runs those alone. Prints a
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
        // A tail row's lean row counts a level, as its child printed them.
        for line in stdout.lines().filter(|l| l.starts_with("LEAN TAIL")) {
            println!("DEFAULT BLOCK MUTANT {} {line}", m.name);
        }
        let elf = crate::test_utils::asm_elf_bytes(m.guest);
        let check = |path: &std::path::Path| -> String {
            let bytes = std::fs::read(path).expect("the mutant's file");
            verdict(BlockLevelsFile::from_bytes(&bytes).and_then(|f| f.verify(&elf)))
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
        let forged = path.with_extension("forged");
        let forged_got = forged.exists().then(|| check(&forged));
        // With the host's check of level 1's columns left out.
        let unchecked = matches!(
            m.expect,
            Expect::RefusedByTheDigestCheck(_) | Expect::RefusedWithAndWithoutTheDigestCheck(..)
        )
        .then(|| {
            let _skip = super::levels::test_hooks::skip_digested_check();
            check(&path)
        });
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
            Expect::RefusedAtProduction(texts, _) => Expect::Refused(texts),
            Expect::RefusedByTheMovedLevels => match level_1_moved {
                Some(true) => Expect::Refused(&[COUNT_DIFFERS]),
                Some(false) => Expect::Refused(&[DOES_NOT_VERIFY]),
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
            Expect::RefusedByTheDigestCheck(texts) => (
                got.starts_with("REFUSED")
                    && texts.iter().any(|t| got.contains(t))
                    && unchecked.as_deref() == Some("ACCEPTED"),
                "",
            ),
            Expect::RefusedWithAndWithoutTheDigestCheck(texts, without) => (
                got.starts_with("REFUSED")
                    && texts.iter().any(|t| got.contains(t))
                    && unchecked.as_deref().is_some_and(|u| {
                        u.starts_with("REFUSED") && without.iter().any(|t| u.contains(t))
                    }),
                "",
            ),
            Expect::RefusedAtProduction(..) | Expect::RefusedByTheMovedLevels => {
                unreachable!("resolved above")
            }
        };
        let matched = matched
            && forged_got
                .as_ref()
                .is_none_or(|f| f.starts_with("REFUSED") && f.contains(DOES_NOT_VERIFY));
        println!(
            "DEFAULT BLOCK MUTANT {} (row {}, {}): {got}{} · expected {want:?}{} · {} · prove \
             {prove_secs:.1}s verify {verify_secs:.1}s",
            m.name,
            m.row,
            m.guest,
            forged_got
                .as_ref()
                .map_or(String::new(), |f| format!(" · code 7 forged: {f}"))
                + &unchecked.as_ref().map_or(String::new(), |u| {
                    format!(" · the host's check left out: {u}")
                }),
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
    let _last = super::last_level::set_last_level_for_test(c.last);
    let elf = crate::test_utils::asm_elf_bytes(m.guest);
    let input = m.input.bytes();
    let run = crate::zf_format::ZfFormat::install(c.format.zf)
        .and_then(|_| {
            super::levels::prove_block_levels_bound(
                &elf,
                &input,
                &super::proof::block_base_options_under(&c.format.zf),
                &c.format,
                &crate::block_whir::BlockOptions::production(),
                WlfmFamily::B3,
                c.stop,
                true,
                true,
                c.binding,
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
    let last = run.proofs.last().expect("a last level");
    let last_level = match (c.binding, run.level1_points.as_deref()) {
        (Level1Binding::Evaluated, Some(points)) => {
            last_level_file_with_points(last, points, c.last, LAST_WIRE_DEFAULT)
        }
        (Level1Binding::Evaluated, None) => Err("a digested run carries its points".into()),
        (Level1Binding::Prepared, _) => last_level_file(last, c.last, LAST_WIRE_DEFAULT),
    };
    let mut file = BlockLevelsFile {
        magic: BlockLevelsFile::MAGIC,
        statement: run.base_proof.statement().to_owned(),
        last_level: last_level.unwrap_or_else(|e| panic!("PROVER REFUSED: the file: {e}")),
    };
    // The binding's version byte (a tail row's file keeps today's version, so
    // only its cut differs), or the row's own in its place.
    let binding_version = match c.binding {
        Level1Binding::Evaluated => super::last_level::LAST_FILE_VERSION_POINTS,
        Level1Binding::Prepared => super::last_level::LAST_FILE_VERSION,
    };
    assert_eq!(
        file.last_level[4], binding_version,
        "{name}: the binding's version"
    );
    if let Some(v) = c.file_version {
        file.last_level[4] = v;
    }
    std::fs::write(&path, file.to_bytes().expect("bytes")).expect("write the mutant's file");
    if c.last != DEFAULT_BLOCK_LAST {
        file.last_level[5] = DEFAULT_BLOCK_LAST.code().expect("a code");
        let forged = std::path::Path::new(&path).with_extension("forged");
        std::fs::write(forged, file.to_bytes().expect("bytes")).expect("write the forged file");
    }
}

/// ★ Cross-posture (`make test-cross-posture`): the default block proved and
/// accepted by the test build is refused by the production build's default
/// verifier, its statement the same block's: by the first check under the
/// evaluation binding, the points' count (the production build's level 1
/// has other tables than the test build's). The test build proves without
/// installing the process format (the other exchanges share its process).
#[test]
#[ignore = "proves a small default block in the test build; run make test-cross-posture"]
fn the_default_block_file_rejects_test_posture() {
    let elf = crate::test_utils::asm_elf_bytes(ACCEPT_GUEST);
    let bytes = if crate::security_posture::TEST_POSTURE {
        let format = blake3_block_format().expect("the default format");
        let run = super::levels::prove_block_levels_bound(
            &elf,
            &[],
            &super::proof::block_base_options_under(&format.zf),
            &format,
            &crate::block_whir::BlockOptions::production(),
            WlfmFamily::B3,
            LevelStop::DEFAULT,
            true,
            true,
            DEFAULT_BLOCK_BINDING,
        )
        .expect("the test build proves the default block");
        let bytes = BlockLevelsFile::of_run(&run)
            .and_then(|f| f.to_bytes())
            .expect("the file");
        BlockLevelsFile::from_bytes(&bytes)
            .and_then(|f| f.verify(&elf))
            .expect("the test build accepts its own default block");
        bytes
    } else {
        Vec::new()
    };
    crate::security_posture::exchange_test_proof("default-block", &bytes, |foreign| {
        let file = BlockLevelsFile::from_bytes(foreign).expect("decode the TEST file");
        let refused = file
            .verify(&elf)
            .expect_err("production accepted the TEST default block");
        println!("DEFAULT BLOCK CROSS POSTURE: {refused}");
        assert!(refused.contains(COUNT_DIFFERS), "{refused}");
    });
}

// ================== the verifier's derivation reads no word ==================

/// The scheduling words a level's column build reads in a prover's process,
/// and the `LFM_HASH` split, each in a child of
/// [`the_verifiers_level_columns_read_no_word`]: its name and environment.
const COLUMN_WORD_CHILDREN: [(&str, &[(&str, &str)]); 6] = [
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
    ("hash-split", &[("LAMBDA_VM_LFM_HASH_SPLIT", "1")]),
];

/// ★ The verifier's level derivation reads no scheduling word: in processes
/// whose `LAMBDA_VM_LEVELS_COLUMNS_TILED`, `LAMBDA_VM_LEVELS_PREPARE_PAR` or
/// `LAMBDA_VM_LEVELS_PREPARE_PARALLEL` is set off its default (each child
/// checks the word took in the prover's column build), a verifier's levels
/// built from one program (the stacked binding of level 1 and the evaluated
/// one of the last level, chips cut into several chunks) have the default
/// process's identities and stack roots, and the prover's build under the
/// word has them too. A process asking for the `LFM_HASH` split is refused by
/// the default entries' format check under BLAKE3.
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
        body("build_level")
            .contains("build_level_bound(program, family, rounds, on_host, at, last, None)"),
        "build_level is the bound build with no statement"
    );
    let build_level = body("build_level_bound");
    for call in [
        "(StackPlace::Host, super::wlfm::ColumnBuild::VERIFIER)",
        "(StackPlace::Card, super::wlfm::ColumnBuild::process())",
        "prepare_wlfm_built(",
    ] {
        assert!(
            build_level.contains(call),
            "build_level must contain `{call}`"
        );
    }
    assert!(
        !build_level.contains("prepare_wlfm_rounds("),
        "build_level builds through the process's words"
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
    use crate::hash_pin::{BlockFamily, ProofFamily};
    assert_eq!(
        std::env::var("DEFAULT_BLOCK_CHILD").as_deref(),
        Ok("columns"),
        "run by its parent"
    );
    let scenario = std::env::var("DEFAULT_BLOCK_COLUMNS").expect("a scenario");
    let process = ColumnBuild::process();
    let took = match scenario.as_str() {
        // Unset: by tiles on one thread, prove layouts made beside.
        "default" | "hash-split" => {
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
    let refused = super::levels::check_process_format_for_tests(WlfmFamily::B3);
    if scenario == "hash-split" {
        let refused = refused.expect_err("the hash split under BLAKE3");
        assert!(refused.contains("LAMBDA_VM_LFM_HASH_SPLIT"), "{refused}");
    } else {
        refused.expect("the default process format");
    }
    let _chunks = super::wlfm::test_format::set_chunk_log(2);
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };
    let mut line = Vec::new();
    for index in [1usize, 2] {
        let level = super::levels::build_level(
            super::b3l_wlfm_tests::honest(),
            WlfmFamily::B3,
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
                super::b3l_wlfm_tests::honest(),
                WlfmFamily::B3,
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
        let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
        let levers = super::levels::levers_for(WlfmFamily::B3, DEFAULT_BLOCK_LAST, index == 2);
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
    let run = super::levels::prove_blake3_block_levels(&elf, &input).expect("the block proves");
    let file = BlockLevelsFile::of_run(&run).expect("the block's file");
    drop(run);
    let format = blake3_block_format().expect("the default format");
    let opts = super::proof::block_base_options_under(&format.zf);
    for round in 1..=2 {
        for measure in [true, false] {
            let t = std::time::Instant::now();
            let plan = super::levels::level_plan_measured(
                &elf,
                &opts,
                &format,
                file.statement.view(),
                WlfmFamily::B3,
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
    file.verify(&elf)
        .expect("the default verifier accepts the block");
    println!("VERIFY WHOLE: {:.3}s", t.elapsed().as_secs_f64());
}

/// Instrument (box): the loop census of a real block's two levels
/// ([`super::loop_census_tests`]), from a default levels file
/// (`LOOP_CENSUS_FILE`, as `prove-block` writes it) and its ELF
/// (`BLOCK_WHIR_ELF`): the verifier's plan from the file's statement, then
/// each level emitted as the verifier emits it. Prints `LOOP CENSUS` lines.
/// Build it at the file's posture (a production file: no `test-security`).
#[test]
#[ignore = "instrument: a real block's file; box only, run alone with --exact"]
fn the_loop_census_of_a_real_blocks_levels() {
    let read = |word: &str| {
        std::fs::read(std::env::var(word).unwrap_or_else(|_| panic!("{word}")))
            .unwrap_or_else(|e| panic!("{word}: {e}"))
    };
    let (elf, bytes) = (read("BLOCK_WHIR_ELF"), read("LOOP_CENSUS_FILE"));
    let file = BlockLevelsFile::from_bytes(&bytes).expect("a levels file");
    drop(bytes);
    let t = std::time::Instant::now();
    let plan = super::levels::verifier_level_plan(
        &elf,
        &blake3_block_format().expect("the default format"),
        file.statement.view(),
        WlfmFamily::B3,
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan");
    println!(
        "LOOP CENSUS plan: {:.3}s · {} groups · posture {}",
        t.elapsed().as_secs_f64(),
        plan.num_groups(),
        crate::security_posture::name()
    );
    for (level, census) in super::loop_census_tests::census_levels(&plan).expect("both levels") {
        println!("{}", census.line(level));
    }
}

/// Instrument (box): level 1 of a real block's levels file
/// (`VERIFY_PIECES_FILE`, as `prove-block` writes it, and `BLOCK_WHIR_ELF`)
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
    let file = BlockLevelsFile::from_bytes(&bytes).expect("a levels file");
    drop(bytes);
    let (_, file_points) =
        super::last_level::read_last_level_file_with_points(&file.last_level, DEFAULT_BLOCK_LAST)
            .expect("a last level with points");
    let plan = super::levels::verifier_level_plan(
        &elf,
        &blake3_block_format().expect("the default format"),
        file.statement.view(),
        WlfmFamily::B3,
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan");
    let t0 = std::time::Instant::now();
    let mut lap = super::verify_stamps::Lap::start();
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
                    crate::tables::types::FEE::new([v(base + 1), v(base + 2), v(base + 3)])
                })
                .collect()
        })
        .collect();
    let mut pieces = Vec::new();
    for points in [&file_points, &seeded] {
        let t = std::time::Instant::now();
        pieces.push(
            super::levels::level1_in_pieces(
                &plan,
                WlfmFamily::B3,
                LevelStop::DEFAULT,
                DEFAULT_BLOCK_LAST,
                points,
                &mut lap,
            )
            .expect("level 1 in pieces"),
        );
        println!(
            "PIECES ORACLE pieces: {:.3}s · peak {}",
            t.elapsed().as_secs_f64(),
            peak()
        );
    }
    let t_whole = std::time::Instant::now();
    let whole = super::levels::build_level_bound(
        plan.closed_block_program().expect("level 1"),
        WlfmFamily::B3,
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
    file.verify(&elf)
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
    let file = BlockLevelsFile::from_bytes(&bytes).expect("a levels file");
    drop(bytes);
    let (_, points) =
        super::last_level::read_last_level_file_with_points(&file.last_level, DEFAULT_BLOCK_LAST)
            .expect("a last level with points");
    let plan = super::levels::verifier_level_plan(
        &elf,
        &blake3_block_format().expect("the default format"),
        file.statement.view(),
        WlfmFamily::B3,
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan");
    pieces_costs(&plan, &points, workers);
}

/// [`level_1_in_pieces_costs_on_a_real_block`]'s measurements on `plan` at
/// `points`, the count pass on `workers` threads.
fn pieces_costs(
    plan: &super::whir_block::WhirBlockPlan,
    points: &[Vec<crate::tables::types::FEE>],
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
            WlfmFamily::B3,
            LevelStop::DEFAULT,
            DEFAULT_BLOCK_LAST,
            points,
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
            real: pieces.totals,
            width: super::compiler::emit_rows(&[], 0, 0)
                .into_array()
                .map(|b| b.width),
            hash_chunking: super::chunking::HashChunking::for_process(
                pieces.totals[super::compiler::chip::HASH],
            ),
            hash16: pieces.hash16,
        };
        let (tables, _, _) = super::wlfm::table_rows(&rows, super::wlfm::wlfm_chunk_log());
        let counts_of: Vec<usize> = {
            let build = super::levels::build_level_shape(
                &rows,
                WlfmFamily::B3,
                super::levels::level_rounds(plan),
                (LevelStop::DEFAULT, 1),
                DEFAULT_BLOCK_LAST,
                Some(*plan.id()),
            )
            .expect("the shape");
            build.artifacts.counts.clone()
        };
        let frame = super::pieces::LevelFrame::new(
            tables,
            &counts_of,
            points,
            pieces.totals,
            pieces.hash16,
            b3_lean,
        )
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
        WlfmFamily::B3,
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
                    crate::tables::types::FEE::new([v, v + v, v * v])
                })
                .collect()
        })
        .collect();
    drop(level);
    pieces_costs(&plan, &points, 4);
}

// ============== the word chips through the default entry ====================

/// Level 1's closed program over `proof` executed: its execution's verdict
/// (the in-guest verifier of the base).
#[cfg(feature = "test-security")]
fn level_1_runs<L: crate::block_whir::LocalPart>(
    plan: &super::whir_block::WhirBlockPlan,
    proof: &crate::block_whir::BlockWhirProof<L>,
) -> Result<(), String> {
    use crate::hash_pin::{BlockFamily, ProofFamily};
    let program = plan.closed_block_program()?;
    let arenas = super::whir_block::block_leaf_arena(plan, proof, 0)?;
    let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
    super::executor::execute(&program, &arenas, &hasher)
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
        &blake3_block_format().expect("the default format"),
        statement,
        WlfmFamily::B3,
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan")
}

/// The host verifier's verdict on a default-format base `proof` under
/// `checks`.
#[cfg(feature = "test-security")]
fn base_verdict<L: crate::block_whir::LocalPart>(
    proof: &crate::block_whir::BlockWhirProof<L>,
    elf: &[u8],
    checks: stark::multilinear_table::batched::VerifierChecks,
) -> String {
    let format = blake3_block_format().expect("the default format");
    let opts = super::proof::block_base_options_under(&format.zf);
    match crate::base_only::with_permit(|| {
        crate::block_whir::verify_block_whir_traced(proof, elf, &opts, &format, false, checks)
    }) {
        Ok(Ok(())) => "ACCEPTED".to_string(),
        Ok(Err(refusal)) => format!("REFUSED: {refusal:?}"),
        Err(e) => format!("REFUSED: {e:?}"),
    }
}

/// ★ Box tier, at the test posture: the word chips at the default format,
/// through the default entry, each in a process of its own
/// ([`child`]):
/// - `test_keccak256` (KECCAK_W, KECCAK_RND and its LOCAL_BYTES) and
///   `test_ecrec` (ECREC_W and ECDAS) proved by
///   [`super::levels::prove_blake3_block_levels`] and their CLI files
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
            ] {
                let elf = crate::test_utils::asm_elf_bytes(guest);
                let run = super::levels::prove_blake3_block_levels(&elf, &[])
                    .unwrap_or_else(|e| panic!("{guest}: the default entry proves: {e}"));
                let bytes = BlockLevelsFile::of_run(&run)
                    .and_then(|f| f.to_bytes())
                    .expect("the file");
                BlockLevelsFile::from_bytes(&bytes)
                    .and_then(|f| f.verify(&elf))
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
            let format = blake3_block_format().expect("the default format");
            crate::zf_format::ZfFormat::install(format.zf).expect("install the format");
            let opts = super::proof::block_base_options_under(&format.zf);
            let elf = crate::test_utils::asm_elf_bytes("test_ecrec");
            FORGE_ECREC_SWAPPED_CHAINS.store(true, Ordering::SeqCst);
            let forged = crate::base_only::with_blake3_levels(|| {
                crate::block_whir::prove_block_whir_local(
                    &elf,
                    &[],
                    &opts,
                    &format,
                    &crate::block_whir::BlockOptions::production(),
                )
            })
            .expect("the forged base proves")
            .0;
            let entry = super::levels::prove_blake3_block_levels(&elf, &[]).err();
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
