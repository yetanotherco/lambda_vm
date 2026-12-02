//! `verify-block --chain-config-hash` takes a 32-byte hexadecimal hash, with
//! or without `0x`, under either pipeline, and refuses anything else before
//! any file is read.

use std::process::Command;

fn verify_block(args: &[&str]) -> (bool, String) {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let missing = dir.path().join("missing");
    let missing = missing.to_str().expect("a UTF-8 path");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cli"));
    cmd.args(["verify-block", missing, missing]).args(args);
    for (name, _) in std::env::vars() {
        if name.starts_with("LAMBDA_VM_") || name.starts_with("BLOCK_WHIR_") {
            cmd.env_remove(name);
        }
    }
    let out = cmd.output().expect("the CLI runs");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn verify_block_parses_the_chain_config_hash_flag() {
    let hash = "de8054a5fce1e2450db9591cf7e54c07a77200849e014bc211d67def16f26586";
    let prefixed = format!("0x{hash}");
    for pipeline in ["levels", "tree"] {
        for value in [hash, prefixed.as_str()] {
            let (ok, stderr) =
                verify_block(&["--pipeline", pipeline, "--chain-config-hash", value]);
            assert!(!ok, "a missing proof file is refused");
            assert!(
                !stderr.contains("chain configuration hash"),
                "{pipeline} {value}: the flag is accepted\n{stderr}"
            );
        }
        for value in [
            "",
            "0x",
            &hash[..63],
            &format!("{hash}00"),
            &hash.replace('d', "x"),
        ] {
            let (ok, stderr) =
                verify_block(&["--pipeline", pipeline, "--chain-config-hash", value]);
            assert!(!ok, "{pipeline} {value:?}");
            assert!(
                stderr.contains("expected a 32-byte hexadecimal chain configuration hash"),
                "{pipeline} {value:?}: refused by the parser\n{stderr}"
            );
        }
    }
}
