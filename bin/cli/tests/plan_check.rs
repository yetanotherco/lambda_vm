//! `plan-check` end to end, on a package of each form the README shows: an output of the program's own
//! bytes, an output in digest mode, and an ethrex guest's. The guests write their input back.
//!
//! Needs the Rust guests (`make compile-programs-rust`), so the tests are ignored: run them with
//! `cargo test --release -p cli --test plan_check -- --ignored`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn guest(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../executor/program_artifacts/rust")
        .join(format!("{name}.elf"))
}

/// Runs the cli: whether it succeeded, and all it printed.
fn cli(args: &[&str]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cli"));
    cmd.args(args);
    for (name, _) in std::env::vars() {
        if name.starts_with("LAMBDA_") || name.starts_with("BLOCK_WHIR_") {
            cmd.env_remove(name);
        }
    }
    let out = cmd.output().expect("the cli runs");
    let said = [&out.stdout[..], &out.stderr[..]].map(String::from_utf8_lossy);
    (out.status.success(), said.concat())
}

struct Case {
    dir: tempfile::TempDir,
    package: String,
    input: String,
}

/// A package of guest `name` made with `form`, and `input` in a file.
fn case(name: &str, form: &[&str], input: &[u8]) -> Case {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let at = |name: &str| dir.path().join(name).to_str().expect("UTF-8").to_string();
    let (vm, package, file) = (at("vm.key"), at("guest.pkg"), at("in.bin"));
    std::fs::write(&file, input).unwrap();
    let (ok, said) = cli(&["vm-key", "-o", &vm]);
    assert!(ok, "{said}");
    let elf = guest(name);
    let elf = elf.to_str().unwrap();
    let (ok, said) = cli(&[&["program-key", &vm, elf, "-o", &package], form].concat());
    assert!(ok, "{said}");
    Case {
        dir,
        package,
        input: file,
    }
}

/// The line `plan-check` prints for the case's input, after checking that it succeeded or not.
fn plan(case: &Case, more: &[&str], good: bool) -> String {
    let args = ["plan-check", &case.package, "--input", &case.input];
    let (ok, said) = cli(&[&args[..], more].concat());
    assert_eq!(ok, good, "{said}");
    let line = said.lines().find(|l| l.starts_with("PLAN {"));
    let line = line.unwrap_or_else(|| panic!("no PLAN line: {said}"));
    assert!(line.contains(&format!("\"ok\":{good}")), "{line}");
    line.into()
}

/// ★ A run of a package whose public output is the program's own bytes. The planned file is kept, and is
/// no proof; a directory that is none, and two inputs of one name, are refused before anything is planned.
#[test]
#[ignore = "needs the Rust guests"]
fn a_raw_output_is_planned() {
    let case = case("commit", &["--output-len", "32"], &[7; 32]);
    let kept = case.dir.path().to_str().unwrap();
    let line = plan(&case, &["--full", "--files", kept], true);
    assert!(line.contains("\"derived\":true"), "{line}");
    // The verifier's report is still read: with the VM's empty files every group is emitted.
    let count = |name: &str| {
        let at = line.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
        let digits = line[at..].split(|c: char| !c.is_ascii_digit()).next();
        digits.unwrap().parse::<u64>().expect(name)
    };
    assert_eq!(count("all"), count("emitted"), "{line}");
    let file = case.dir.path().join("in.plan");
    let file = file.to_str().unwrap();
    let (ok, said) = cli(&["verify-program", &case.package, file]);
    assert!(!ok && said.contains("Verification failed"), "{said}");

    let args = ["plan-check", &case.package, "--input", &case.input];
    let (ok, said) = cli(&[&args[..], &["--files", file]].concat());
    assert!(!ok && said.contains("no such directory"), "{said}");
    let (ok, said) = cli(&[&args[..], &[&case.input, "--files", kept]].concat());
    assert!(!ok && said.contains("two inputs"), "{said}");
    // A run of another output than the package is for is refused.
    std::fs::write(&case.input, [7; 31]).unwrap();
    let line = plan(&case, &[], false);
    assert!(line.contains("public bytes"), "{line}");
}

/// ★ A run of a package in digest mode, whose verify needs the output or `--digest-only`.
#[test]
#[ignore = "needs the Rust guests"]
fn a_digest_output_is_planned() {
    let case = case("output_digest", &["--digest"], b"an output of any length");
    plan(&case, &[], true);
    plan(&case, &["--counted"], true);
}

/// ★ A run of an ethrex guest's package: mainnet's needs nothing more, and an unknown chain's needs the
/// hash its verifier trusts, as a proof of it does.
#[test]
#[ignore = "needs the Rust guests"]
fn an_ethrex_output_is_planned_with_the_chain_its_verifier_needs() {
    let hash = |byte: u8| format!("{byte:02x}").repeat(32);
    let mut output = vec![0x11; 192];
    output[96..120].fill(0);
    output[120..128].copy_from_slice(&257u64.to_be_bytes());
    output[160..].fill(0x33);
    let case = case("commit", &["--ethrex"], &output);
    let line = plan(&case, &[], false);
    assert!(line.contains("unknown chain ID 257"), "{line}");
    plan(&case, &["--chain-config-hash", &hash(0x33)], true);
    let line = plan(&case, &["--chain-config-hash", &hash(0x34)], false);
    assert!(line.contains("hash mismatch"), "{line}");
    output[120..128].copy_from_slice(&1u64.to_be_bytes());
    let mainnet = "de8054a5fce1e2450db9591cf7e54c07a77200849e014bc211d67def16f26586";
    for (i, byte) in output[160..].iter_mut().enumerate() {
        *byte = u8::from_str_radix(&mainnet[2 * i..2 * i + 2], 16).unwrap();
    }
    std::fs::write(&case.input, &output).unwrap();
    plan(&case, &[], true);
}
