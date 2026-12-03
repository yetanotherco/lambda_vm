//! Guest fixture for LFM challenge-replay and wrap tests.

use std::path::PathBuf;

use stark::proof::options::ProofOptions;

use crate::recursion::MIN_PROOF_OPTIONS;

pub const FIXTURE_INNER_ELF: &str = "continuation-fixture";

/// Log2 of the first trace segment used in register boundary tests. The
/// 48-cycle fixture commits before the 32-cycle boundary and halts after it.
pub const FIXTURE_EPOCH_LOG2: u32 = 5;

/// Proof options the fixture is proved under: the `min` preset, which is the
/// cheapest to generate. It is explicitly NOT a secure parameter set — this
/// fixture exists to exercise byte layout and Merkle structure, not to stand in
/// for a production proof's security.
pub fn fixture_options() -> ProofOptions {
    MIN_PROOF_OPTIONS
}

/// Repository root, derived from this crate's manifest directory.
fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("prover/ has a parent")
        .to_path_buf()
}

/// Reads a recursion-suite guest ELF (built by `make compile-recursion-elfs`).
pub fn read_inner_elf() -> Vec<u8> {
    let path = workspace_root().join(format!(
        "executor/program_artifacts/recursion/{FIXTURE_INNER_ELF}.elf"
    ));
    std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "failed to read {} — run `make compile-recursion-elfs`: {e}",
            path.display()
        )
    })
}
