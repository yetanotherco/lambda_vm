//! The default block pipeline reads its format from one constant
//! (`BlockFormat::DEFAULT`): a retired format word, and a word only the
//! prover's own test build reads, are refused by name before either command
//! reads a file. Both commands run the block's production posture.

use prover::env_words::TEST_BUILD_ONLY;
use prover::lfm::last_level::COMPRESSION_ENV;
use std::process::Command;

/// The format words a block command once read and this build reads nowhere:
/// each is refused as a word this build does not read.
const RETIRED: [&str; 8] = [
    "LAMBDA_VM_B3_BASE_CAP",
    "LAMBDA_VM_B3_BASE_FINAL",
    "LAMBDA_VM_B3_BASE_GROUP",
    "LAMBDA_VM_B3_BASE_ROUNDS",
    "LAMBDA_VM_B3_BASE_GKR",
    "LAMBDA_VM_WHIR_LEAF_QUERY",
    "LAMBDA_VM_LFM_HASH_SPLIT",
    "LAMBDA_VM_LAST_LEVEL_WIRE",
];

/// Words only the prover's own test build reads (the process WHIR format's,
/// the last level's, the in-process cluster's), each at a value a test arm
/// once took: a production build has no reader for them and refuses each by
/// name. The test also runs every word of `TEST_BUILD_ONLY`.
const TEST_ONLY: [(&str, &str); 7] = [
    ("LAMBDA_VM_ZF_WHIR_BLOWUP", "4"),
    ("LAMBDA_VM_ZF_WHIR_STACK", "26"),
    ("LAMBDA_VM_ZF_WHIR_GRIND_BITS", "20"),
    ("LAMBDA_VM_LAST_LEVEL_BLOWUP", "8"),
    ("LAMBDA_VM_LAST_LEVEL_SHRINK", "2"),
    ("LAMBDA_VM_LAST_LEVEL_EVALUATED", "0"),
    ("LAMBDA_VM_CLUSTER", "inproc:2"),
];

/// The CLI on the default pipeline, every word above removed from its
/// environment and then `extra` set.
fn run(args: &[&str], extra: &[(&str, &str)]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cli"));
    cmd.args(args).env_remove(COMPRESSION_ENV);
    for word in RETIRED.into_iter().chain(TEST_BUILD_ONLY.iter().copied()) {
        cmd.env_remove(word);
    }
    for (name, value) in extra {
        cmd.env(name, value);
    }
    let out = cmd.output().expect("the CLI runs");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn the_default_block_commands_refuse_retired_and_test_only_words_by_name() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let missing = dir.path().join("missing");
    let missing = missing.to_str().expect("a UTF-8 path");
    let proof = dir.path().join("block.proof");
    let proof = proof.to_str().expect("a UTF-8 path");
    let commands: [(&str, Vec<&str>); 2] = [
        ("prove", vec!["prove", missing, "-o", proof]),
        ("verify", vec!["verify", missing, missing]),
    ];
    for (name, args) in &commands {
        // No word set: the command goes on to read its file, which is missing.
        let (ok, stderr) = run(args, &[]);
        assert!(!ok, "{name}: a missing file fails the command");
        assert!(
            stderr.contains("Failed to read"),
            "{name}: the file is read when no word is set\n{stderr}"
        );
        for word in RETIRED {
            let (ok, stderr) = run(args, &[(word, "1")]);
            assert!(!ok, "{name} under {word}");
            assert!(
                stderr.contains(word) && stderr.contains("is not a word this build reads"),
                "{name} under {word}: the refusal names it\n{stderr}"
            );
            assert!(
                !stderr.contains("Failed to read"),
                "{name} under {word}: refused before any file is read\n{stderr}"
            );
        }
        // A word only the prover's own test build reads is refused by name
        // too, before any file is read: this build has no reader for it.
        let every = TEST_BUILD_ONLY.iter().map(|&word| (word, "1"));
        for (word, value) in TEST_ONLY.into_iter().chain(every) {
            assert!(TEST_BUILD_ONLY.contains(&word), "{word}: a test build word");
            let (ok, stderr) = run(args, &[(word, value)]);
            assert!(!ok, "{name} under {word}={value}");
            assert!(
                stderr.contains(word)
                    && stderr.contains("read by the prover's own test build only"),
                "{name} under {word}={value}: the refusal names it\n{stderr}"
            );
            assert!(
                !stderr.contains("Failed to read"),
                "{name} under {word}={value}: refused before any file is read\n{stderr}"
            );
        }
    }
}

/// The default block commands print `BLOCK POSTURE SET` on stderr before the
/// missing file fails the command.
#[test]
fn the_default_block_commands_run_the_posture() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let missing = dir.path().join("missing");
    let missing = missing.to_str().expect("a UTF-8 path");
    let proof = dir.path().join("block.proof");
    let proof = proof.to_str().expect("a UTF-8 path");
    for args in [
        vec!["prove", missing, "-o", proof],
        vec!["verify", missing, missing],
    ] {
        let (ok, stderr) = run(&args, &[]);
        assert!(!ok, "{}: a missing file fails the command", args[0]);
        let posture = stderr
            .find("BLOCK POSTURE SET")
            .unwrap_or_else(|| panic!("{}: the posture line\n{stderr}", args[0]));
        let read = stderr.find("Failed to read").expect("the missing file");
        assert!(
            posture < read,
            "{}: the posture comes first\n{stderr}",
            args[0]
        );
    }
}

#[test]
fn the_proof_commands_refuse_retired_flags_before_reading_a_file() {
    for command in ["prove", "verify"] {
        for flag in [
            "--blowup",
            "--cells",
            "--cycles",
            "--elements",
            "--whir",
            "--continuations",
            "--epoch-size-log2",
        ] {
            let (ok, stderr) = run(&[command, flag], &[]);
            assert!(!ok, "{command} {flag}");
            assert!(stderr.contains(&format!("{flag} was removed")), "{stderr}");
            let with_value = format!("{flag}=2");
            let (ok, stderr) = run(&[command, &with_value], &[]);
            assert!(!ok, "{command} {with_value}");
            assert!(stderr.contains(&format!("{flag} was removed")), "{stderr}");
        }
    }
}

#[test]
fn deprecated_commands_dispatch_and_print_one_warning() {
    for (old, new, args) in [
        ("prove-block", "prove", &["missing", "-o", "proof"][..]),
        ("verify-block", "verify", &["proof", "missing"][..]),
        ("prove-block-base", "prove-base", &["missing"][..]),
    ] {
        let (ok, legacy) = run(&[&[old], args].concat(), &[]);
        assert!(!ok, "{old}: missing file");
        let (ok, canonical) = run(&[&[new], args].concat(), &[]);
        assert!(!ok, "{new}: missing file");
        assert!(canonical.contains("Failed to read"), "{canonical}");
        let (line, rest) = legacy.split_once('\n').expect("warning line");
        assert_eq!(line, format!("warning: `{old}` is deprecated; use `{new}`"));
        assert_eq!(rest, canonical);
    }
}

#[test]
fn help_lists_only_the_current_command_spellings() {
    let output = Command::new(env!("CARGO_BIN_EXE_cli"))
        .arg("--help")
        .output()
        .expect("the CLI runs");
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).expect("help is UTF-8");
    for name in ["prove", "verify", "prove-base"] {
        assert!(
            help.lines()
                .any(|line| line.split_whitespace().next() == Some(name)),
            "{help}"
        );
    }
    for name in ["prove-block", "verify-block", "prove-block-base"] {
        assert!(!help.contains(name), "{help}");
    }

    let output = Command::new(env!("CARGO_BIN_EXE_cli"))
        .args(["prove", "--help"])
        .output()
        .expect("the CLI runs");
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).expect("help is UTF-8");
    assert!(
        help.contains("The default is 4. Added times are relative to level 1."),
        "{help}"
    );
}

#[test]
fn the_base_command_refuses_poseidon1() {
    let (ok, stderr) = run(&["prove-base", "missing", "--base", "p1"], &[]);
    assert!(!ok);
    assert!(
        stderr.contains("the Poseidon1 block base was removed"),
        "{stderr}"
    );
}

#[test]
fn the_compression_flag_overrides_the_prover_word_and_the_verifier_ignores_it() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    let missing = missing.to_str().unwrap();
    let extra = [(COMPRESSION_ENV, "unlisted")];
    let (ok, stderr) = run(&["prove", missing, "-o", missing], &extra);
    assert!(!ok && stderr.contains("LAMBDA_VM_COMPRESSION: unknown proof compression level"));
    let (ok, stderr) = run(
        &["prove", missing, "-o", missing, "--compression", "3"],
        &extra,
    );
    assert!(
        !ok && stderr.contains("Failed to read ELF file"),
        "{stderr}"
    );
    let (ok, stderr) = run(&["verify", missing, missing], &extra);
    assert!(
        !ok && stderr.contains("Failed to read block proof"),
        "{stderr}"
    );
}
