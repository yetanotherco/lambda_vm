//! With the `code-dict` feature: the dictionary of known contract codes (src/code_dict.rs),
//! built from the committed named list `code_dict.list` and the codes in `code_dict.bin`
//! (tooling/gp2-code-dict/fetch-codes.py writes it from the list). Every code is hashed
//! with Keccak-256 here and the build stops on any code that is not its line's hash, on a
//! missing or an extra code, and on a malformed list (`code_dict_build::build`). The
//! index written to OUT_DIR is made from those hashes. Without the feature nothing is read.

#[path = "code_dict_build.rs"]
mod code_dict_build;

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=code_dict_build.rs");
    if std::env::var_os("CARGO_FEATURE_CODE_DICT").is_none() {
        return;
    }
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let list_path = dir.join("code_dict.list");
    let bin_path = dir.join("code_dict.bin");
    println!("cargo:rerun-if-changed={}", list_path.display());
    println!("cargo:rerun-if-changed={}", bin_path.display());
    let list = std::fs::read_to_string(&list_path)
        .unwrap_or_else(|e| panic!("code-dict: cannot read {}: {e}", list_path.display()));
    let bin = std::fs::read(&bin_path).unwrap_or_else(|e| {
        panic!(
            "code-dict: cannot read {} ({e}); write it with \
             tooling/gp2-code-dict/fetch-codes.py from code_dict.list",
            bin_path.display()
        )
    });
    let keccak256 = |data: &[u8]| {
        use tiny_keccak::{Hasher, Keccak};
        let mut hasher = Keccak::v256();
        hasher.update(data);
        let mut out = [0u8; 32];
        hasher.finalize(&mut out);
        out
    };
    let entries = code_dict_build::parse_list(&list).unwrap_or_else(|e| panic!("code-dict: {e}"));
    let codes = code_dict_build::parse_codes(&bin).unwrap_or_else(|e| panic!("code-dict: {e}"));
    let (index, image) = code_dict_build::build(&entries, &codes, &keccak256)
        .unwrap_or_else(|e| panic!("code-dict: {e}"));
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    std::fs::write(out.join("code_dict.idx"), index).unwrap();
    std::fs::write(out.join("code_dict.codes"), image).unwrap();
}
