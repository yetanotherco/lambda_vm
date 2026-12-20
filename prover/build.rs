//! Lane 125: the chain-code stamp (rule and coverage in `chain_code.rs`). A fixed key records the
//! stamp of the build that wrote it; a verifier loads a key by the keyed path only when the stamps
//! are equal, and re-derives the chain otherwise. Any read error fails the build.

include!("chain_code.rs");

fn main() {
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("dir"));
    let ws = manifest.parent().expect("workspace root").to_path_buf();
    let crates = chain_crates(&manifest, &[ws.join("bin/cli")]).unwrap_or_else(|e| panic!("{e}"));
    let files = chain_files(&ws, &crates).unwrap_or_else(|e| panic!("{e}"));
    for c in &crates {
        println!("cargo:rerun-if-changed={}", c.join("src").display());
        println!("cargo:rerun-if-changed={}", c.join("Cargo.toml").display());
        if c.join("build.rs").exists() {
            println!("cargo:rerun-if-changed={}", c.join("build.rs").display());
        }
    }
    for f in ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"] {
        println!("cargo:rerun-if-changed={}", ws.join(f).display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("chain_code.rs").display()
    );
    let bytes = read_all(&files).unwrap_or_else(|e| panic!("{e}"));
    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| k.strip_prefix("CARGO_FEATURE_").map(str::to_string))
        .collect();
    features.sort();
    let stamp = chain_digest(&bytes, &features);
    let hex: String = stamp.iter().map(|b| format!("{b:02x}")).collect();
    println!("cargo:rustc-env=LAMBDA_VM_CHAIN_CODE={hex}");
    println!("cargo:rustc-env=LAMBDA_VM_CHAIN_CODE_FILES={}", files.len());
    println!(
        "cargo:rustc-env=LAMBDA_VM_CHAIN_CODE_FEATURES={}",
        features.join(",")
    );
    kc_source(&ws, &manifest);
}

/// kcsound stage 3: `LAMBDA_VM_KC_SOURCE`, BLAKE3 of the K / C body's sources (every file of the
/// kc-body crate's `src/`, and the prover's classifier, key grammar, adapter, builder, bundle
/// loader and `whir_block.rs`, where the K / C arm `emit_kc_group` and its rows live), sorted
/// paths and bytes; no features (one bundle for every verifier build). A K / C
/// bundle stores the digest of the build that made it and a verifier refuses another
/// (`lfm::kc_bundle::KC_SOURCE_DIGEST`). Any read error fails the build.
fn kc_source(ws: &std::path::Path, manifest: &std::path::Path) {
    let mut paths = Vec::new();
    walk_all(&manifest.join("kc-body/src"), &mut paths).unwrap_or_else(|e| panic!("{e}"));
    for f in [
        "whir_block_kc.rs",
        "kc_shape.rs",
        "kc_adapter.rs",
        "builder.rs",
        "kc_bundle.rs",
        "whir_block.rs",
    ] {
        paths.push(manifest.join("src/lfm").join(f));
    }
    let mut files: Vec<(String, std::path::PathBuf)> = paths
        .into_iter()
        .map(|p| {
            let rel = p
                .strip_prefix(ws)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            (rel, p)
        })
        .collect();
    files.sort();
    for (_, p) in &files {
        println!("cargo:rerun-if-changed={}", p.display());
    }
    let bytes = read_all(&files).unwrap_or_else(|e| panic!("{e}"));
    let mut h = blake3::Hasher::new();
    h.update(b"lambda-vm/kc-source/v1\0");
    h.update(&(bytes.len() as u64).to_le_bytes());
    for (r, b) in &bytes {
        h.update(&(r.len() as u64).to_le_bytes());
        h.update(r.as_bytes());
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    }
    let hex: String = h
        .finalize()
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("cargo:rustc-env=LAMBDA_VM_KC_SOURCE={hex}");
}
