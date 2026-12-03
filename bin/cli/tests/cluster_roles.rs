//! The TCP roles run the CLI's process posture: `worker` and `prove
//! --topology` print the `BLOCK POSTURE SET` line with every posture knob set
//! when the environment leaves it unset, and jemalloc never purging, before
//! they read a file; a runner error is printed as `cluster: <error>`.
//!
//! Mutation: drop `Commands::Worker` from the commands `main` applies the
//! posture for and the worker's line is missing.

use prover::lfm::block_settings::{POSTURE, POSTURE_TREE_CACHE_KNOB};
use std::process::Command;

fn run(args: &[&str]) -> (bool, String) {
    let binary =
        std::env::var_os("NEXTEST_BIN_EXE_cli").unwrap_or_else(|| env!("CARGO_BIN_EXE_cli").into());
    let mut command = Command::new(binary);
    command
        .args(args)
        .env_remove("_RJEM_MALLOC_CONF")
        .env_remove("MALLOC_CONF");
    for &(name, _) in POSTURE {
        command.env_remove(name);
    }
    let output = command.output().expect("the CLI runs");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn the_cluster_roles_run_the_clis_posture() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let missing = dir.path().join("missing");
    let missing = missing.to_str().expect("a UTF-8 path");
    let proof = dir.path().join("block.proof");
    let proof = proof.to_str().expect("a UTF-8 path");
    for args in [
        &["worker", missing, "0"][..],
        &["prove", missing, "--topology", missing, "-o", proof],
    ] {
        let (ok, stderr) = run(args);
        assert!(!ok, "{args:?}: a missing topology fails the command");
        let posture = stderr
            .lines()
            .find(|line| line.starts_with("BLOCK POSTURE SET: "))
            .unwrap_or_else(|| panic!("{args:?}: no posture line\n{stderr}"));
        for &(name, value) in POSTURE {
            let word = if name == POSTURE_TREE_CACHE_KNOB {
                format!("{name}=")
            } else {
                format!("{name}={value}")
            };
            assert!(posture.contains(&word), "{args:?} {word}: {posture}");
        }
        assert!(
            posture.contains("jemalloc: never purge (dirty -1, muzzy -1)"),
            "{posture}"
        );
        assert!(
            stderr.lines().any(|line| line.starts_with("cluster: ")),
            "{args:?}: the runner's error\n{stderr}"
        );
        assert!(!std::path::Path::new(proof).exists());
    }
}
