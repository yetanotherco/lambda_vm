//! Every verifier opening goes through the capped, exact-length check.
//!
//! A leaf is hashed with no tag, and a 64-byte leaf is hashed like a parent, so
//! a fold that takes a path of any length accepts an internal node as a leaf
//! (`cap.rs`, `an_internal_node_as_leaf_hash_is_rejected_only_by_the_length_check`).
//! The proof format is frozen, so a leaf tag is not available; what stands
//! between that forgery and a verifier is the route: `CappedRoot` /
//! `verify_merkle_path_to_cap_from_leaf_hash` hold the path to `depth − c` and
//! the index below `2^depth`. The bare fold is crate-private; this census keeps
//! the plain entries (which take a depth and check it, but are not the
//! verifiers' route) out of the proving crates' shipped sources (test files and
//! test modules are a test's), and pins the capped route in the three modules
//! whose verifiers open trees.

use std::path::{Path, PathBuf};

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let name = path.file_name().unwrap().to_string_lossy();
            let test_file = name.ends_with("_tests.rs")
                || name == "tests.rs"
                || path.components().any(|c| c.as_os_str() == "tests");
            if !test_file {
                out.push(path);
            }
        }
    }
}

#[test]
fn no_proving_crate_names_a_plain_merkle_route() {
    let root = workspace();
    let mut files = Vec::new();
    for dir in [
        "crypto/multilinear/src",
        "crypto/stark/src",
        "prover/src",
        "bin/cli/src",
    ] {
        rust_files(&root.join(dir), &mut files);
    }
    assert!(
        files.len() > 100,
        "census read {} files: wrong root?",
        files.len()
    );
    let forbidden = [
        "verify_merkle_path(",
        "verify_merkle_path::<",
        "verify_merkle_path_from_leaf_hash",
        "fold_merkle_path",
        "proof::verify_merkle",
    ];
    let mut hits = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).expect("read");
        // A file's own test module is a test's, not a verifier's.
        let shipped = text.split("\n#[cfg(test)]\nmod tests").next().unwrap_or("");
        for (n, line) in shipped.lines().enumerate() {
            // Code only: a comment may name the fold it describes.
            let code = line.split("//").next().unwrap_or("");
            if let Some(name) = forbidden.iter().find(|f| code.contains(**f)) {
                hits.push(format!("{}:{}: {name}", file.display(), n + 1));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "a plain Merkle route outside the capped check (use CappedRoot):\n{}",
        hits.join("\n")
    );
}

#[test]
fn the_verifiers_open_trees_through_the_capped_check() {
    let root = workspace();
    for file in [
        "crypto/multilinear/src/whir_commit.rs",
        "crypto/multilinear/src/whir_round.rs",
    ] {
        let text = std::fs::read_to_string(root.join(file)).expect("read");
        assert!(
            text.contains("CappedRoot"),
            "{file} no longer opens through CappedRoot"
        );
    }
    // The capped check itself holds the exact length and the index range.
    let cap = std::fs::read_to_string(root.join("crypto/crypto/src/merkle_tree/cap.rs"))
        .expect("read cap.rs");
    let body = cap
        .split("pub fn verify_merkle_path_to_cap_from_leaf_hash")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("the capped check's body");
    assert!(
        body.contains("siblings.len() != depth - c") && body.contains("index >> depth != 0"),
        "the capped check lost its exact-length or index check:\n{body}"
    );
    // The one other route, a tree's openings together, holds the same two: every position under
    // `2^depth`, and the climb of exactly `depth` levels that ends on one node.
    let frontier = std::fs::read_to_string(root.join("crypto/crypto/src/merkle_tree/frontier.rs"))
        .expect("read frontier.rs");
    let body = |name: &str| {
        let rest = frontier.split(name).nth(1).expect(name);
        rest.split("\n}\n").next().unwrap().to_string()
    };
    assert!(body("pub fn verify_frontier").contains("if !in_tree(depth, "));
    assert!(body("fn in_tree").contains("positions.all(|at| at >> depth == 0)"));
    let climb = body("fn climb");
    assert!(climb.contains("for level in 0..depth {"), "{climb}");
    assert!(
        climb.contains("top.next().is_none().then_some(root)"),
        "{climb}"
    );
    // It is the WHIR round verifier's alone, behind the chain's own path form.
    let mut files = Vec::new();
    for dir in ["crypto", "prover/src", "bin/cli/src"] {
        rust_files(&root.join(dir), &mut files);
    }
    let users: Vec<_> = files
        .iter()
        .filter(|file| !file.ends_with("merkle_tree/frontier.rs"))
        .filter(|file| {
            let text = std::fs::read_to_string(file).expect("read");
            text.contains("verify_frontier")
        })
        .collect();
    assert_eq!(
        users,
        [&root.join("crypto/multilinear/src/whir_round.rs")],
        "a new caller of the frontier check"
    );
}
