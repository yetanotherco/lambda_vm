//! The K / C body crate's gates (stage 2): `prover/kc-body` has no features, no dependencies, no
//! `cfg`, no `static`, no `unsafe`, no `std`; its public API is the snapshot in `API.txt`; its
//! builder trait returns only its own opaque associated types.

use std::path::PathBuf;

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kc-body")
}

fn sources() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = std::fs::read_dir(crate_dir().join("src"))
        .expect("kc-body/src")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read_to_string(&p).expect("source"),
            )
        })
        .collect();
    v.sort();
    v
}

/// The public API, one item a line: every `pub` line, and every item of the builder trait.
fn api() -> String {
    let mut out = String::new();
    for (name, src) in sources() {
        let mut in_trait = false;
        for line in src.lines() {
            let t = line.trim();
            if t.starts_with("pub trait ") {
                in_trait = true;
            }
            let item = t.starts_with("pub ")
                || (in_trait && (t.starts_with("fn ") || t.starts_with("type ")));
            if item {
                out.push_str(&format!("{name}: {t}\n"));
            }
            if in_trait && t == "}" {
                in_trait = false;
            }
        }
    }
    out
}

#[test]
fn kc_body_crate_gates() {
    let toml = std::fs::read_to_string(crate_dir().join("Cargo.toml")).expect("Cargo.toml");
    assert!(!toml.contains("[features]"), "kc-body declares features");
    let deps = toml
        .split("[dependencies]")
        .nth(1)
        .expect("a [dependencies] section");
    let listed: Vec<&str> = deps
        .lines()
        .map(str::trim)
        .take_while(|l| !l.starts_with('['))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    assert!(
        listed.is_empty(),
        "kc-body depends on {listed:?} (allowlist: none)"
    );
    for section in ["[dev-dependencies]", "[build-dependencies]", "[target"] {
        assert!(!toml.contains(section), "kc-body has {section}");
    }
    let srcs = sources();
    assert!(srcs.iter().any(|(n, _)| n == "lib.rs"));
    for (name, src) in &srcs {
        for banned in [
            "#[cfg",
            "cfg!(",
            "cfg_attr",
            "static mut",
            "unsafe ",
            "unsafe{",
            "unsafe(",
            "thread_local",
            "std::",
            "extern crate std",
            "include!",
            "env!(",
            "Cell<",
            "RefCell",
            "Atomic",
            "as usize as",
            "as *",
        ] {
            assert!(
                !src.contains(banned),
                "kc-body/src/{name} contains `{banned}`"
            );
        }
    }
    // No `static` item (a `'static` lifetime is not one).
    for (name, src) in &srcs {
        for line in src.lines() {
            let t = line.trim_start();
            let t = t.strip_prefix("pub ").unwrap_or(t);
            let t = t.strip_prefix("pub(crate) ").unwrap_or(t);
            assert!(
                !t.starts_with("static "),
                "kc-body/src/{name} declares a static: {line}"
            );
        }
    }
    let lib = &srcs.iter().find(|(n, _)| n == "lib.rs").unwrap().1;
    assert!(lib.contains("#![no_std]") && lib.contains("#![forbid(unsafe_code)]"));
    // Opaque returns: every builder operation returns one of the trait's own associated types.
    let tr = lib
        .split("pub trait KcBuild")
        .nth(1)
        .expect("the builder trait");
    let tr = &tr[..tr.find("\n}").expect("trait end")];
    let items: Vec<String> = tr
        .split("fn ")
        .skip(1)
        .map(|it| {
            // The signature ends at the first `;` outside brackets (an array type holds one).
            let mut depth = 0i32;
            let end = it
                .char_indices()
                .find(|&(_, c)| {
                    match c {
                        '(' | '[' => depth += 1,
                        ')' | ']' => depth -= 1,
                        _ => {}
                    }
                    c == ';' && depth == 0
                })
                .map_or(it.len(), |(i, _)| i);
            let it = &it[..end];
            format!("fn {}", it.split_whitespace().collect::<Vec<_>>().join(" "))
        })
        .collect();
    for line in items.iter().map(String::as_str) {
        let Some(ret) = line.split("->").nth(1).map(str::trim) else {
            // No return: nothing flows back to the body.
            continue;
        };
        // An array of the trait's own wires is as opaque as one.
        let ret = ret.trim_end_matches(';');
        let inner = ret
            .strip_prefix('[')
            .and_then(|r| r.split_once(';'))
            .map_or(ret, |(t, n)| {
                assert!(
                    n.trim().trim_end_matches(']').parse::<usize>().is_ok(),
                    "{line}"
                );
                t.trim()
            });
        assert!(
            inner.starts_with("Self::") && !inner.contains(['(', '<', '[', ',']),
            "a builder operation returns `{ret}`: {line}"
        );
    }
    let want = std::fs::read_to_string(crate_dir().join("API.txt")).expect("API.txt");
    let got = api();
    assert_eq!(
        want, got,
        "kc-body's public API moved: review it, then make kc-body/API.txt exactly this:\n{got}"
    );
}
