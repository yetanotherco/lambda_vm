//! Lane 125 (review R-160-KEYLOAD F1): the chain-code stamp. A BLAKE3 digest of the source that
//! defines the fixed chain (the prover's own source, the crypto crates the protocol runs on, the
//! executor, and the workspace lock file), each file folded as its path relative to the workspace
//! and its bytes, in sorted path order. A fixed key records the stamp of the build that wrote it;
//! a verifier loads a key by the keyed path only when the stamps are equal, and re-derives the
//! chain otherwise. Feature-independent: a cuda build and a cuda-less build of one tree stamp alike.

use std::path::{Path, PathBuf};

const ROOTS: &[&str] = &[
    "prover/src",
    "crypto/crypto/src",
    "crypto/ecsm/src",
    "crypto/ethrex-crypto/src",
    "crypto/math/src",
    "crypto/multilinear/src",
    "crypto/stark/src",
    "executor/src",
];

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let ws = manifest.parent().expect("workspace root").to_path_buf();
    let mut files = Vec::new();
    for r in ROOTS {
        let d = ws.join(r);
        println!("cargo:rerun-if-changed={}", d.display());
        walk(&d, &mut files);
    }
    let lock = ws.join("Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock.display());
    files.push(lock);
    let mut rel: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|p| {
            let r = p
                .strip_prefix(&ws)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            (r, p)
        })
        .collect();
    rel.sort();
    let mut h = blake3::Hasher::new();
    h.update(b"lambda-vm/chain-code/v1\0");
    for (r, p) in &rel {
        let bytes = std::fs::read(p).unwrap_or_default();
        h.update(&(r.len() as u64).to_le_bytes());
        h.update(r.as_bytes());
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    println!(
        "cargo:rustc-env=LAMBDA_VM_CHAIN_CODE={}",
        h.finalize().to_hex()
    );
    println!("cargo:rustc-env=LAMBDA_VM_CHAIN_CODE_FILES={}", rel.len());
}
