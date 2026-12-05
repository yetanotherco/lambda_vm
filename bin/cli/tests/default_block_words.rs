//! The default block pipeline pins its format, so both `prove` and
//! `verify` refuse every format word in their environment
//! (`prover::lfm::levels::default_block_refused_words`) by name, before they
//! read a file. Both commands run the block's production posture.

use prover::lfm::{last_level::COMPRESSION_ENV, levels::default_block_refused_words};
use std::process::Command;

/// The CLI on the default pipeline, every refused word removed from its
/// environment and then `extra` set.
fn run(args: &[&str], extra: &[(&str, &str)]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cli"));
    cmd.args(args).env_remove(COMPRESSION_ENV);
    for word in default_block_refused_words() {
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
fn the_default_block_commands_refuse_every_format_word_by_name() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let missing = dir.path().join("missing");
    let missing = missing.to_str().expect("a UTF-8 path");
    let proof = dir.path().join("block.proof");
    let proof = proof.to_str().expect("a UTF-8 path");
    let commands: [(&str, Vec<&str>); 2] = [
        ("prove", vec!["prove", missing, "-o", proof]),
        ("verify", vec!["verify", missing, missing]),
    ];
    let words = default_block_refused_words();
    assert!(words.len() >= 26, "{words:?}");
    for (name, args) in &commands {
        // No word set: the command goes on to read its file, which is missing.
        let (ok, stderr) = run(args, &[]);
        assert!(!ok, "{name}: a missing file fails the command");
        assert!(
            stderr.contains("Failed to read"),
            "{name}: the file is read when no word is set\n{stderr}"
        );
        for &word in &words {
            let (ok, stderr) = run(args, &[(word, "1")]);
            assert!(!ok, "{name} under {word}");
            assert!(
                stderr.contains(word) && stderr.contains("the default block pins its format"),
                "{name} under {word}: the refusal names it\n{stderr}"
            );
            assert!(
                !stderr.contains("Failed to read"),
                "{name} under {word}: refused before any file is read\n{stderr}"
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

#[test]
fn verify_refuses_last_level_measurement_words() {
    for (name, value) in [
        ("LAMBDA_VM_LAST_LEVEL_BLOWUP", "8"),
        ("LAMBDA_VM_LAST_LEVEL_SHRINK", "3"),
        ("LAMBDA_VM_LAST_LEVEL_BLOWUP", ""),
    ] {
        let (ok, stderr) = run(&["verify", "missing", "missing"], &[(name, value)]);
        assert!(!ok && stderr.contains(name), "{stderr}");
    }
}
