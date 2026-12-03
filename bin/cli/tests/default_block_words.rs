//! The default block pipeline pins its format, so both `prove-block` and
//! `verify-block` refuse every format word in their environment
//! (`prover::lfm::levels::default_block_refused_words`) by name, before they
//! read a file. Both commands run the block's production posture.

use prover::lfm::levels::default_block_refused_words;
use std::process::Command;

/// The CLI on the default pipeline, every refused word removed from its
/// environment and then `extra` set.
fn run(args: &[&str], extra: &[(&str, &str)]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cli"));
    cmd.args(args);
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
        ("prove-block", vec!["prove-block", missing, "-o", proof]),
        ("verify-block", vec!["verify-block", missing, missing]),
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
        vec!["prove-block", missing, "-o", proof],
        vec!["verify-block", missing, missing],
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
fn the_generic_commands_refuse_retired_proof_flags() {
    for prefix in [
        ["prove", "missing", "-o", "proof"].as_slice(),
        ["verify", "proof", "missing"].as_slice(),
    ] {
        for (flag, value) in [
            ("--whir", None),
            ("--continuations", None),
            ("--epoch-size-log2", Some("20")),
        ] {
            let mut args = prefix.to_vec();
            args.push(flag);
            args.extend(value);
            let (ok, stderr) = run(&args, &[]);
            assert!(!ok);
            assert!(stderr.contains(&format!("{flag} was removed")), "{stderr}");
        }
    }
}

#[test]
fn the_base_command_refuses_poseidon1() {
    let (ok, stderr) = run(&["prove-block-base", "missing", "--base", "p1"], &[]);
    assert!(!ok);
    assert!(
        stderr.contains("the Poseidon1 block base was removed"),
        "{stderr}"
    );
}
