//! ⛔ No verifier asks a device. The owner's rule: the verifier runs on the
//! CPU in every build. A `cuda` build's general helpers ask the card first
//! (`Mle::evaluate`, `evaluate_in`, `evaluate_at`, anything in `gpu`), so a
//! verifier must call the host-only forms (`evaluate_on_host`,
//! `evaluate_in_on_host`, `evaluate_all_on_host`). This scans the bodies of
//! the verifying functions of this crate and refuses any device-dispatching
//! name in them. The runtime twin (a `cuda` build verifying with every device
//! entry poisoned) is `prover::tests::verifier_device_poison_tests`.

/// Each file and the verifying functions in it whose bodies are scanned.
const VERIFIERS: &[(&str, &str, &[&str])] = &[
    (
        "whir_chain.rs",
        include_str!("whir_chain.rs"),
        &[
            "verify",
            "verify_weighted",
            "verify_grouped",
            "verify_joint",
            "verify_chain",
            "round_form_round",
            "verify_final",
            "verify_final_against",
            "check_nonce",
            "check_grind",
            "require_out_of_domain",
            "check_round_form",
            "check_round_form_union",
            "check_index_domain",
        ],
    ),
    (
        "whir_round.rs",
        include_str!("whir_round.rs"),
        &[
            "verify",
            "verify_grouped",
            "verify_joint",
            "successor_value",
            "check_grouped_shape",
        ],
    ),
    (
        "whir_commit.rs",
        include_str!("whir_commit.rs"),
        &[
            "verify_opening",
            "verify_opening_capped",
            "verify_joint_opening_capped",
            "fold_coset",
        ],
    ),
    (
        "stacked_eval.rs",
        include_str!("stacked_eval.rs"),
        &["verify", "verify_ood", "verify_traced", "verify_traced_ood"],
    ),
    (
        "sumcheck.rs",
        include_str!("sumcheck.rs"),
        &["verify", "verify_rounds"],
    ),
    ("gkr.rs", include_str!("gkr.rs"), &["verify"]),
    (
        "gkr_lockstep.rs",
        include_str!("gkr_lockstep.rs"),
        &["verify", "verify_checked"],
    ),
    (
        "claim_reduce.rs",
        include_str!("claim_reduce.rs"),
        &["verify", "check_shape"],
    ),
    (
        "constraint_argument.rs",
        include_str!("constraint_argument.rs"),
        &["verify", "verify_core", "verify_statements"],
    ),
    ("batch.rs", include_str!("batch.rs"), &["verify"]),
    (
        "logup.rs",
        include_str!("logup.rs"),
        &["claim_statements", "claim_row_point", "claim_programs"],
    ),
];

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

#[test]
fn no_verifying_function_asks_a_device() {
    let mut hits = Vec::new();
    for (file, src, names) in VERIFIERS {
        for name in *names {
            let Some(text) = body(src, name) else {
                panic!("{file}: no `fn {name}` (renamed? update the census)");
            };
            for line in text.lines() {
                let code = line.split("//").next().unwrap_or("");
                if let Some(word) = DEVICE.iter().find(|w| code.contains(**w)) {
                    hits.push(format!("{file} fn {name}: `{word}` in `{}`", line.trim()));
                }
            }
        }
    }
    assert!(
        hits.is_empty(),
        "a verifier asks the device (use the host-only forms):\n{}",
        hits.join("\n")
    );
}

/// The census reads what it claims: the scanner finds a dispatching call in
/// a body that has one.
#[test]
fn the_census_sees_a_dispatching_call() {
    let src = "fn verify<F>(p: &Mle<F>) -> F {\n    p.evaluate(&[]).unwrap()\n}\n";
    let text = body(src, "verify").expect("the body");
    assert!(DEVICE.iter().any(|w| text.contains(w)));
}
