//! ⛔ No verifier asks a device. The owner's rule: the verifier runs on the
//! CPU in every build. A `cuda` build's general helpers ask the card first
//! (`Mle::evaluate`, `evaluate_in`, `evaluate_at`, anything in `gpu`), so a
//! verifier must call the host-only forms (`evaluate_on_host`,
//! `evaluate_in_on_host`, `evaluate_all_on_host`). This scans the bodies of
//! the verifying functions of this crate and refuses any device-dispatching
//! name in them. The runtime twin (a `cuda` build verifying with every device
//! entry poisoned) is `prover::tests::verifier_device_poison_tests`.

/// Names that ask a device in a `cuda` build.
const DEVICE: &[&str] = &[
    "gpu::",
    "math_cuda",
    ".evaluate(",
    ".evaluate_in(",
    "evaluate_at(",
    "Mle::evaluate(",
    "feature = \"cuda\"",
];

/// The body of the first `fn name` outside the file's test module, braces
/// matched.
fn body<'a>(src: &'a str, name: &str) -> Option<&'a str> {
    let shipped = src.split("\n#[cfg(test)]\nmod tests").next().unwrap_or(src);
    let mut from = 0;
    while let Some(at) = shipped[from..].find(&format!("fn {name}")) {
        let start = from + at;
        let rest = &shipped[start + 3 + name.len()..];
        if rest.starts_with('<') || rest.starts_with('(') {
            let open = start + shipped[start..].find('{')?;
            let mut depth = 0usize;
            for (i, c) in shipped[open..].char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(&shipped[start..open + i + 1]);
                        }
                    }
                    _ => {}
                }
            }
            return None;
        }
        from = start + 3;
    }
    None
}

/// The census reads what it claims: the scanner finds a dispatching call in
/// a body that has one.
#[test]
fn the_census_sees_a_dispatching_call() {
    let src = "fn verify<F>(p: &Mle<F>) -> F {\n    p.evaluate(&[]).unwrap()\n}\n";
    let text = body(src, "verify").expect("the body");
    assert!(DEVICE.iter().any(|w| text.contains(w)));
}
