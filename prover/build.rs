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
}
