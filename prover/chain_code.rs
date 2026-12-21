// Lane 125 (reviews R-160-KEYLOAD F1, R-160-FV-FINAL Fable L1 / Astra F1): the chain-code stamp's
// rule, shared by `build.rs` (`include!`) and the prover's tests (`#[path]`). A BLAKE3 digest of:
// - every file (any extension: Rust, included assembly, test data) under `src/`, plus the
//   `Cargo.toml` and any `build.rs`, of the prover, of every crate reachable from it through
//   `path = "..."` dependencies (transitively), and of the CLI (`bin/cli`);
// - the workspace's `Cargo.toml`, `Cargo.lock` and `rust-toolchain.toml`, and this file, so a change of
//   the rule itself moves the stamp;
// - the build's enabled cargo features (`CARGO_FEATURE_*`), sorted.
// Each file is folded as its path relative to the workspace and its bytes, in sorted path order.
// Any read error fails (the build panics): no file is skipped silently. Test-only sources are kept
// in: telling them apart needs every `cfg(test)` gate checked, and keeping them costs only a
// re-cut K / C bundle after a test-only change (fail closed).

#[allow(dead_code)]
pub fn path_deps(manifest: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in manifest.lines() {
        let line = line.split('#').next().unwrap_or("");
        let mut rest = line;
        while let Some(at) = rest.find("path") {
            let after = rest[at + 4..].trim_start();
            if let Some(after) = after.strip_prefix('=') {
                let after = after.trim_start();
                if let Some(after) = after.strip_prefix('"')
                    && let Some(end) = after.find('"')
                {
                    out.push(after[..end].to_string());
                    rest = &after[end + 1..];
                    continue;
                }
            }
            rest = &rest[at + 4..];
        }
    }
    out
}

#[allow(dead_code)]
fn walk_all(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) -> Result<(), String> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("chain code: read {}: {e}", dir.display()))?;
    for e in entries {
        let e = e.map_err(|e| format!("chain code: an entry of {}: {e}", dir.display()))?;
        let p = e.path();
        let t = e
            .file_type()
            .map_err(|err| format!("chain code: {}: {err}", p.display()))?;
        if t.is_dir() {
            walk_all(&p, out)?;
        } else {
            out.push(p);
        }
    }
    Ok(())
}

/// The crate directories the stamp covers, from `start` (a crate directory) through its path
/// dependencies, plus `extra` crate directories; canonical, sorted, unique.
#[allow(dead_code)]
pub fn chain_crates(
    start: &std::path::Path,
    extra: &[std::path::PathBuf],
) -> Result<Vec<std::path::PathBuf>, String> {
    let canon = |p: &std::path::Path| {
        std::fs::canonicalize(p).map_err(|e| format!("chain code: {}: {e}", p.display()))
    };
    let mut todo = vec![canon(start)?];
    for x in extra {
        todo.push(canon(x)?);
    }
    let mut seen: Vec<std::path::PathBuf> = Vec::new();
    while let Some(dir) = todo.pop() {
        if seen.contains(&dir) {
            continue;
        }
        let manifest = dir.join("Cargo.toml");
        let text = std::fs::read_to_string(&manifest)
            .map_err(|e| format!("chain code: read {}: {e}", manifest.display()))?;
        for dep in path_deps(&text) {
            todo.push(canon(&dir.join(dep))?);
        }
        seen.push(dir);
    }
    seen.sort();
    Ok(seen)
}

/// Every file the stamp folds for `crates` under the workspace `ws`: `(path relative to ws,
/// absolute path)`, sorted.
#[allow(dead_code)]
pub fn chain_files(
    ws: &std::path::Path,
    crates: &[std::path::PathBuf],
) -> Result<Vec<(String, std::path::PathBuf)>, String> {
    let ws = std::fs::canonicalize(ws).map_err(|e| format!("chain code: {}: {e}", ws.display()))?;
    let mut files = Vec::new();
    for c in crates {
        walk_all(&c.join("src"), &mut files)?;
        files.push(c.join("Cargo.toml"));
        let build = c.join("build.rs");
        if build.exists() {
            files.push(build);
        }
    }
    for f in [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "prover/chain_code.rs",
    ] {
        files.push(ws.join(f));
    }
    let mut rel = Vec::with_capacity(files.len());
    for p in files {
        let r = p
            .strip_prefix(&ws)
            .map_err(|_| format!("chain code: {} is outside the workspace", p.display()))?
            .to_string_lossy()
            .replace('\\', "/");
        rel.push((r, p));
    }
    rel.sort();
    rel.dedup_by(|a, b| a.0 == b.0);
    Ok(rel)
}

/// The stamp over `(relative path, bytes)` files and the enabled `features`.
#[allow(dead_code)]
pub fn chain_digest(files: &[(String, Vec<u8>)], features: &[String]) -> [u8; 32] {
    let mut features = features.to_vec();
    features.sort();
    features.dedup();
    let mut h = blake3::Hasher::new();
    h.update(b"lambda-vm/chain-code/v2\0");
    h.update(&(features.len() as u64).to_le_bytes());
    for f in &features {
        h.update(&(f.len() as u64).to_le_bytes());
        h.update(f.as_bytes());
    }
    h.update(&(files.len() as u64).to_le_bytes());
    for (r, bytes) in files {
        h.update(&(r.len() as u64).to_le_bytes());
        h.update(r.as_bytes());
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }
    *h.finalize().as_bytes()
}

/// Reads every file of `files`; any error fails.
#[allow(dead_code)]
pub fn read_all(files: &[(String, std::path::PathBuf)]) -> Result<Vec<(String, Vec<u8>)>, String> {
    files
        .iter()
        .map(|(r, p)| {
            std::fs::read(p)
                .map(|b| (r.clone(), b))
                .map_err(|e| format!("chain code: read {}: {e}", p.display()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> Vec<(String, Vec<u8>)> {
        vec![
            ("prover/src/a.rs".into(), b"fn a() {}".to_vec()),
            ("executor/src/vm/x.S".into(), b"nop".to_vec()),
        ]
    }

    /// A different feature set, a different stamp; the order of the features does not matter.
    #[test]
    fn lane125_a_different_feature_set_gives_a_different_stamp() {
        let f = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let a = chain_digest(&files(), &f(&["BLAKE2B_320", "EXT4"]));
        assert_eq!(a, chain_digest(&files(), &f(&["EXT4", "BLAKE2B_320"])));
        assert_ne!(
            a,
            chain_digest(&files(), &f(&["BLAKE2B_320", "EXT4", "CUDA"]))
        );
        assert_ne!(a, chain_digest(&files(), &f(&["BLAKE2B_320"])));
        let mut other = files();
        other[1].1[0] ^= 1;
        assert_ne!(
            a,
            chain_digest(&other, &f(&["BLAKE2B_320", "EXT4"])),
            "a non-Rust file"
        );
    }

    /// An unreadable crate source fails; nothing is skipped.
    #[test]
    fn lane125_a_read_error_fails() {
        let tmp = std::env::temp_dir().join(format!("chain-code-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("c")).unwrap();
        std::fs::write(tmp.join("c/Cargo.toml"), "[package]\n").unwrap();
        // No src/ under the crate: an error, not an empty list.
        let crates = vec![std::fs::canonicalize(tmp.join("c")).unwrap()];
        assert!(chain_files(&tmp, &crates).is_err());
        // A listed file that is gone: an error.
        let gone = vec![("x".to_string(), tmp.join("missing.rs"))];
        assert!(read_all(&gone).is_err());
        // A path dependency that does not exist: an error.
        std::fs::write(
            tmp.join("c/Cargo.toml"),
            "[dependencies]\nd = { path = \"../d\" }\n",
        )
        .unwrap();
        assert!(chain_crates(&tmp.join("c"), &[]).is_err());
        assert_eq!(
            path_deps("a = { path = \"../x\" } # path = \"y\"\n"),
            vec!["../x"]
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
