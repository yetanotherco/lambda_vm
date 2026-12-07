use super::{
    TEST_BUILD_ONLY, VALUES, Value, WORDS, check_names, check_names_in, check_vars, closest,
    covered, registered, value_of,
};

/// Names under the registry's prefixes that are not environment words: the
/// LFM chips' and tables' names and the probes' statement tags.
const NOT_WORDS: &[&str] = &[
    "LFM_B3R_BLOCK_PROBE_V2",
    "LFM_B3R_PROBE_V1",
    "LFM_BALU",
    "LFM_BITDEC",
    "LFM_BLAKE3",
    "LFM_CHIP",
    "LFM_CONST",
    "LFM_HASH",
    "LFM_HASH16",
    "LFM_HASH_SPLIT",
    "LFM_HINT",
    "LFM_KECCAK",
    "LFM_LANES",
    "LFM_PUBLIC",
    "LFM_RANGE",
    "LFM_SELECT",
    "LFM_XALU",
];

/// Unregistered words a test names on purpose, to show they refuse: among
/// them the format words the block once read (the CLI's test).
const REFUSED_EXAMPLES: &[&str] = &[
    "LAMBDA_VM_BLOCK_SPILL_TARGET_GIB",
    "BLOCK_WHIR_BASE",
    "LAMBDA_VM_B3_BASE_CAP",
    "LAMBDA_VM_B3_BASE_FINAL",
    "LAMBDA_VM_B3_BASE_GKR",
    "LAMBDA_VM_B3_BASE_GROUP",
    "LAMBDA_VM_B3_BASE_ROUNDS",
    "LAMBDA_VM_LAST_LEVEL_WIRE",
    "LAMBDA_VM_LFM_HASH_SPLIT",
    "LAMBDA_VM_WHIR_LEAF_QUERY",
];

#[test]
fn the_registry_is_sorted_unique_and_documented() {
    for pair in WORDS.windows(2) {
        assert!(pair[0].0 < pair[1].0, "{} then {}", pair[0].0, pair[1].0);
    }
    for &(word, doc) in WORDS {
        assert!(covered(word), "{word}: not under a registered prefix");
        assert!(
            word.bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
            "{word}"
        );
        assert!(
            !doc.trim().is_empty() && !doc.contains('\n'),
            "{word}: one doc line"
        );
    }
}

/// An unregistered word under a registered prefix refuses, naming the
/// closest registered word; registered words and other prefixes pass.
#[test]
fn an_unregistered_word_refuses_naming_the_closest() {
    assert!(check_names(["LAMBDA_VM_DETERMINISTIC_GRIND", "LFM_EXEC_PARALLEL"]).is_ok());
    assert!(check_names(["PATH", "BLOCK_WHIR_NARROW", "TABLE_PARALLELISM"]).is_ok());
    assert!(
        check_names([concat!("BLOCK_WHIR", "_ARGUES")]).is_err(),
        "a BLOCK_WHIR_ typo"
    );
    let typo = concat!("LAMBDA_VM_DETERMINISTIC", "_GRIN");
    let why = check_names(["PATH", typo]).unwrap_err();
    assert!(
        why.starts_with(typo) && why.contains("did you mean LAMBDA_VM_DETERMINISTIC_GRIND?"),
        "{why}"
    );
    // A word a change removed refuses too: the memory target's old name.
    let old = REFUSED_EXAMPLES[0];
    assert!(!registered(old));
    let why = check_names([old]).unwrap_err();
    assert!(why.contains("LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB"), "{why}");
    assert_eq!(
        closest(concat!("LFM_EXEC", "_PARALEL")),
        "LFM_EXEC_PARALLEL"
    );
    for &(word, _) in WORDS {
        assert!(check_names([word]).is_ok(), "{word}");
    }
}

/// The words only the prover's own test build reads are every process-format
/// and last-level word and the in-process cluster's, each registered as test
/// only. This (test) build passes them; any other build refuses each by name,
/// and still passes every other registered word.
#[test]
fn a_production_build_refuses_the_test_build_words_by_name() {
    for pair in TEST_BUILD_ONLY.windows(2) {
        assert!(pair[0] < pair[1], "{} then {}", pair[0], pair[1]);
    }
    let expected: Vec<&str> = WORDS
        .iter()
        .map(|&(word, _)| word)
        .filter(|word| {
            word.starts_with(concat!("LAMBDA_VM", "_ZF_"))
                || word.starts_with(concat!("LAMBDA_VM", "_LAST_LEVEL_"))
                || *word == concat!("LAMBDA_VM", "_CLUSTER")
        })
        .collect();
    assert_eq!(TEST_BUILD_ONLY, expected.as_slice());
    assert_eq!(
        TEST_BUILD_ONLY.len(),
        17,
        "11 format, 5 last-level, 1 cluster"
    );
    for &word in TEST_BUILD_ONLY {
        let doc = WORDS
            .iter()
            .find(|&&(w, _)| w == word)
            .map(|&(_, doc)| doc)
            .unwrap_or_else(|| panic!("{word}: registered"));
        assert!(doc.starts_with("test only"), "{word}: {doc}");
        assert!(
            check_names([word]).is_ok(),
            "{word}: the test build reads it"
        );
        assert!(check_names_in([word], true).is_ok(), "{word}");
        let why = check_names_in(["PATH", word, "LFM_EXEC_PARALLEL"], false).unwrap_err();
        assert_eq!(
            why,
            format!(
                "{word} is read by the prover's own test build only; this build \
                 refuses it rather than ignore it. Unset it"
            )
        );
    }
    for &(word, _) in WORDS {
        assert_eq!(
            check_names_in([word], false).is_ok(),
            !TEST_BUILD_ONLY.contains(&word),
            "{word}"
        );
    }
    // An unregistered word is still refused as one, in either build.
    let typo = concat!("LAMBDA_VM_ZF_WHIR", "_BLOWUPS");
    for test_build in [true, false] {
        let why = check_names_in([typo], test_build).unwrap_err();
        assert!(why.contains("is not a word this build reads"), "{why}");
    }
}

/// The words a file names: in Rust, a string literal that is a whole word;
/// in a script, Makefile, workflow or test list, a word set (`WORD=`) or on
/// a line that unsets or removes words.
fn words_in(text: &str, rust: bool) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let unsets =
            line.contains("unset ") || line.contains("env_remove") || line.contains("export ");
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let rest = &bytes[i..];
            let at_prefix = super::PREFIXES
                .iter()
                .any(|p| rest.starts_with(p.as_bytes()));
            let boundary = i == 0 || {
                let c = bytes[i - 1];
                !(c.is_ascii_alphanumeric() || c == b'_')
            };
            if !(at_prefix && boundary) {
                i += 1;
                continue;
            }
            let len = rest
                .iter()
                .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || **b == b'_')
                .count();
            // ASCII by the scan above, so a char boundary. A word that ends
            // in `_` is a prefix (`"LAMBDA_VM_ZF_"`), not a word.
            let word = &line[i..i + len];
            let before = if i > 0 { bytes[i - 1] } else { 0 };
            let after = bytes.get(i + len).copied().unwrap_or(0);
            let named = if rust {
                before == b'"' && after == b'"'
            } else {
                after == b'=' || unsets || (before == b'"' && after == b'"')
            };
            if named && !word.ends_with('_') {
                out.push(word.to_string());
            }
            i += len.max(1);
        }
    }
    out
}

/// Every word the workspace reads or sets is registered: string literals in
/// every Rust file, and the words the Makefile, scripts, workflows, test
/// lists and benches set. A word missing here would refuse the run that
/// sets it.
#[test]
fn every_word_read_or_set_in_the_workspace_is_registered() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let skip = [
        "target",
        ".git",
        "thoughts",
        "program_artifacts",
        "shared_target",
        "node_modules",
        "env_words",
    ];
    let mut stack = vec![root.clone()];
    let mut unregistered = std::collections::BTreeMap::<String, String>::new();
    let mut files = 0;
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("a readable directory") {
            let path = entry.expect("an entry").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if !skip.contains(&name) {
                    stack.push(path);
                }
                continue;
            }
            let rust = name.ends_with(".rs");
            let script = name == "Makefile"
                || [".sh", ".py", ".yml", ".yaml", ".toml", ".txt"]
                    .iter()
                    .any(|e| name.ends_with(e));
            if !(rust || script) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            files += 1;
            for word in words_in(&text, rust) {
                if !registered(&word)
                    && !NOT_WORDS.contains(&word.as_str())
                    && !REFUSED_EXAMPLES.contains(&word.as_str())
                {
                    unregistered
                        .entry(word)
                        .or_insert_with(|| path.display().to_string());
                }
            }
        }
    }
    assert!(files > 500, "the scan read the workspace ({files} files)");
    assert!(
        unregistered.is_empty(),
        "unregistered words (add each to env_words::WORDS with one line): {unregistered:#?}"
    );
}

/// The scan reads each spelling it is meant to.
#[test]
fn the_scan_finds_literals_and_settings() {
    let rust = concat!("let a = \"LAMBDA_VM", "_X\"; // LAMBDA_VM_Y\n");
    assert_eq!(words_in(rust, true), ["LAMBDA_VM_X"]);
    let script = concat!(
        "LAMBDA_VM",
        "_A=1 cmd LAMBDA_VM_B\n",
        "unset LAMBDA_VM",
        "_C LFM",
        "_D\n",
        "# LAMBDA_VM_E is read\n"
    );
    assert_eq!(
        words_in(script, false),
        ["LAMBDA_VM_A", "LAMBDA_VM_C", "LFM_D"]
    );
}

#[test]
fn the_value_list_is_sorted_and_its_prefixed_words_registered() {
    for pair in VALUES.windows(2) {
        assert!(pair[0].0 < pair[1].0, "{} then {}", pair[0].0, pair[1].0);
    }
    for &(word, _) in VALUES {
        assert!(!covered(word) || registered(word), "{word}");
    }
}

/// A switch or number word set to a value it does not take refuses before
/// any work, naming the word, the value and what it takes; good values,
/// and words that name a form, pass.
#[test]
fn a_bad_value_refuses_at_startup_naming_what_it_takes() {
    let switch = "LAMBDA_VM_DETERMINISTIC_GRIND";
    let count = "LAMBDA_VM_PINNED_POOL_GIB";
    let decimal = "LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB";
    for (name, good) in [
        (switch, "1"),
        (switch, " off "),
        (switch, ""),
        (count, "30"),
        (decimal, "2.5"),
        ("BLOCK_WHIR_LAYOUT_WORKERS", "4"),
        ("LAMBDA_VM_COMPRESSION", "anything a form parser reads"),
    ] {
        assert!(check_vars([(name, good)]).is_ok(), "{name}={good}");
    }
    for (name, bad, takes) in [
        (switch, "true", "0, 1, off or on"),
        (count, "2.5", "a whole number"),
        (decimal, "lots", "a decimal number"),
        ("BLOCK_WHIR_LAYOUT_WORKERS", "all", "a whole number"),
    ] {
        let why = check_vars([("PATH", "/bin"), (name, bad)]).unwrap_err();
        assert_eq!(why, format!("{name}={bad:?} is refused: it takes {takes}"));
    }
    // An unknown word refuses before any value is read.
    let typo = concat!("LAMBDA_VM_DETERMINISTIC", "_GRIN");
    let why = check_vars([(switch, "true"), (typo, "1")]).unwrap_err();
    assert!(why.starts_with(typo), "{why}");
}

/// The constants naming words (`const NAME: &str = "WORD";`) in `text`.
fn word_consts(text: &str, into: &mut std::collections::HashMap<String, String>) {
    for line in text.lines() {
        let Some(rest) = line.trim_start().split("const ").nth(1) else {
            continue;
        };
        let Some((name, rest)) = rest.split_once(": &str = \"") else {
            continue;
        };
        if let Some((word, _)) = rest.split_once("\";") {
            into.insert(name.trim().to_string(), word.to_string());
        }
    }
}

/// Every word a switch or number reader reads in the workspace is in
/// [`VALUES`] with its kind, so the startup check covers it.
#[test]
fn every_switch_and_number_reader_is_in_the_value_list() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let skip = ["target", ".git", "thoughts", "shared_target", "env_words"];
    let mut stack = vec![root];
    let mut texts = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("a readable directory") {
            let path = entry.expect("an entry").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if !skip.contains(&name) {
                    stack.push(path);
                }
            } else if name.ends_with(".rs")
                && !path.ends_with("math/src/env_word.rs")
                && let Ok(text) = std::fs::read_to_string(&path)
            {
                texts.push((path.display().to_string(), text));
            }
        }
    }
    let mut consts = std::collections::HashMap::new();
    for (_, text) in &texts {
        word_consts(text, &mut consts);
    }
    let readers: [(&str, bool); 8] = [
        ("env_word::switch_or(", true),
        ("env_word::switch(", true),
        ("env_word::switch_word(", true),
        ("diagnostic_word(", true),
        ("env_word::number(", false),
        ("env_word::number::<", false),
        ("env_word::number_word(", false),
        ("env_word::number_word::<", false),
    ];
    let mut read = 0;
    let mut wrong = Vec::new();
    for (path, text) in &texts {
        for (call, switch) in readers {
            for (at, _) in text.match_indices(call) {
                let mut rest = &text[at + call.len()..];
                if call.ends_with("::<") {
                    // Past the type argument to the call's own parenthesis.
                    rest = rest.split_once('(').map_or("", |(_, r)| r);
                }
                let arg = rest.trim_start();
                let word = if let Some(lit) = arg.strip_prefix('"') {
                    lit.split('"').next().unwrap_or("").to_string()
                } else {
                    let ident: String = arg
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
                        .collect();
                    let last = ident.rsplit("::").next().unwrap_or("");
                    match consts.get(last) {
                        Some(word) => word.clone(),
                        None => continue,
                    }
                };
                if word.is_empty() {
                    continue;
                }
                read += 1;
                match value_of(&word) {
                    Some(Value::Switch) if switch => {}
                    Some(Value::Count | Value::Decimal) if !switch => {}
                    other => wrong.push(format!("{word} ({call}, {path}): listed {other:?}")),
                }
            }
        }
    }
    assert!(read > 60, "the scan found the readers ({read})");
    assert!(wrong.is_empty(), "{wrong:#?}");
}
