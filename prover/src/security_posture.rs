//! The security posture this build proves and verifies under: the production
//! one everywhere, a low-security TEST one in the prover crate's own unit-test
//! binary built with the `test-security` feature, and nowhere else.
//!
//! # Production security
//!
//! The default WHIR target is 128 bits. The `security-160` Cargo feature sizes
//! WHIR queries for 160 with 18 query-grinding bits. The default posture's
//! weakest round has 129.06 bits under
//! [BCHKS25 Theorem 4.6](https://www.math.toronto.edu/swastik/rs-proximity-gaps-2025.pdf#page=28)
//! (mutual correlated agreement up to the Johnson radius), whose bound is
//! proven in [DKT26 Theorem 5.12](https://eprint.iacr.org/2026/2056) and machine-checked in
//! [ArkLib](https://github.com/Verified-zkEVM/ArkLib). Summing all errors in the default published
//! block proof gives about 123 bits. BLAKE3's 256-bit output caps the claim at
//! 128 bits.
//!
//! # What the test posture changes
//!
//! Only parameters whose job is soundness and whose price is time:
//!
//! - every WHIR chain (the base proof's and the W-LFM levels'): its query
//!   count is sized for [`TEST_CHAIN_SECURITY_BITS`] instead of
//!   [`crate::multilinear_prove::CHAIN_SECURITY_BITS`], and it grinds at most
//!   [`TEST_GRIND_BITS`] bits instead of the format's 18 (or 20). The W-LFM
//!   blowup-4 count is then derived by the same rule rather than pinned at
//!   [`crate::lfm::wlfm::WLFM_B4_QUERIES`].
//! - every STARK proof whose options come from
//!   [`crate::lfm::proof::aggregation_wrap_options_under`] (the LFM proofs) or
//!   [`crate::lfm::proof::block_base_options_under`] (the STARK block's base
//!   epochs): its query count is re-derived for [`TEST_CHAIN_SECURITY_BITS`]
//!   at its own blowup, and it grinds at most [`TEST_GRIND_BITS`] bits.
//!
//! Nothing else moves: the format (caps, folds, stacks, blowups, leaf order,
//! trees, hashes), the AIRs and the statements are the production ones. So a
//! byte identity between two arms of one build is as meaningful under either
//! posture, and the prover and every verifier of one build (host, in-guest,
//! levels) agree, because each derives its parameters from the same function.
//!
//! # How it is selected, and why nothing else can select it
//!
//! [`TEST_POSTURE`] is `cfg!(all(test, feature = "test-security"))`: true only
//! in the prover crate's own lib-test binary built with
//! `--features test-security`. Every non-test build (the release prover, the
//! verifier binaries, the integration tests, the guests) compiles the lib
//! without `cfg(test)`, so it proves and verifies at production even with the
//! feature on: the `const` assertion below makes that a compile error to
//! break, and `tests/security_posture.rs` checks it from a build with the
//! feature on. There is no environment knob: nothing a process reads at run
//! time selects it.
//!
//! The box jobs build two lib-test binaries: the timing one without the
//! feature (production), the gates' and the identity step's with it. The
//! timing harness (`rta_a_real_block_through_its_levels`) is the same test in
//! both, so it prints the build's posture (`RTA POSTURE: …`) and refuses to
//! run when `RTA_POSTURE` names another.
//!
//! # Default proof bytes
//!
//! With both features off, each function here is the identity or returns a
//! default constant. The default lib-test binary pins the production chain
//! programs' digests in `lfm::whir_chain_tests`.

use stark::proof::options::ProofOptions;

/// ★ Whether this build proves under the TEST posture: the prover crate's
/// unit-test binary built with `--features test-security`, and nothing else.
pub const TEST_POSTURE: bool = cfg!(all(test, feature = "test-security"));

// A build of the library that is not its own unit-test binary can never prove
// or verify under the test posture, whatever features it was built with.
#[cfg(not(test))]
const _: () = assert!(!TEST_POSTURE);

/// The security target the test posture sizes every query count for.
pub const TEST_CHAIN_SECURITY_BITS: u8 = 32;

/// The most proof-of-work bits any grind spends under the test posture.
pub const TEST_GRIND_BITS: u8 = 8;

/// The target a WHIR chain's query count (and the round form's later counts)
/// is sized for in this build: [`crate::multilinear_prove::CHAIN_SECURITY_BITS`],
/// or [`TEST_CHAIN_SECURITY_BITS`] under the test posture.
pub const fn chain_security_bits() -> u8 {
    if TEST_POSTURE {
        TEST_CHAIN_SECURITY_BITS
    } else {
        crate::multilinear_prove::CHAIN_SECURITY_BITS
    }
}

/// The bits a WHIR chain grinds in this build when its format says `bits`:
/// `bits`, or at most [`TEST_GRIND_BITS`] under the test posture.
pub const fn whir_grind_bits(bits: u8) -> u8 {
    if TEST_POSTURE && bits > TEST_GRIND_BITS {
        TEST_GRIND_BITS
    } else {
        bits
    }
}

/// The query count a W-LFM chain at blowup 4 runs in this build, `derived`
/// being the count the rule gives it: the pinned
/// [`crate::lfm::wlfm::WLFM_B4_QUERIES`] by default, or `derived` under
/// the test posture or with `security-160`.
#[cfg(feature = "parallel")]
pub const fn wlfm_b4_queries(derived: usize) -> usize {
    if TEST_POSTURE || cfg!(feature = "security-160") {
        derived
    } else {
        crate::lfm::wlfm::WLFM_B4_QUERIES
    }
}

/// `options` as this build proves and verifies them: unchanged, or under the
/// test posture with at most [`TEST_GRIND_BITS`] grind bits and the query
/// count the STARK rule gives [`TEST_CHAIN_SECURITY_BITS`] at their blowup.
pub fn stark_options(options: ProofOptions) -> ProofOptions {
    if !TEST_POSTURE {
        return options;
    }
    let grinding_factor = options.grinding_factor.min(TEST_GRIND_BITS);
    let derived = stark::proof::options::GoldilocksCubicProofOptions::with_params(
        options.blowup_factor,
        TEST_CHAIN_SECURITY_BITS,
        grinding_factor,
    )
    .expect("the test posture's target exceeds its grind at every blowup");
    ProofOptions {
        fri_number_of_queries: derived.fri_number_of_queries,
        grinding_factor,
        ..options
    }
}

/// The line a process proving under the test posture prints under the
/// format banner; `None` (nothing printed) at production.
pub fn banner() -> Option<String> {
    TEST_POSTURE.then(|| {
        format!(
            "SECURITY POSTURE: TEST (test-security build) · chains {TEST_CHAIN_SECURITY_BITS} bits · \
             grind <= {TEST_GRIND_BITS} bits · not a production proof"
        )
    })
}

/// The posture's name, as the timing harness prints it and `RTA_POSTURE`
/// spells it.
pub const fn name() -> &'static str {
    if TEST_POSTURE { "test" } else { "production" }
}

/// The box gate runs the same fixtures in both unit-test binaries. The first
/// writes the verified TEST proof, and the second reads it into aligned wire
/// storage for the production verifier.
#[cfg(test)]
pub(crate) fn exchange_test_proof(file: &str, proof: &[u8], check_foreign: impl FnOnce(&[u8])) {
    let dir = std::env::var_os("LAMBDA_VM_TEST_POSTURE_PROOFS")
        .expect("run both postures with make test-cross-posture");
    let path = std::path::PathBuf::from(dir).join(file);
    if TEST_POSTURE {
        std::fs::write(path, proof).expect("write the verified TEST proof");
    } else {
        let bytes = std::fs::read(path).expect("read the verified TEST proof");
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        aligned.extend_from_slice(&bytes);
        check_foreign(&aligned);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zf_format::ZfFormat;

    /// `ProofOptions` has no `PartialEq`: compare every field through `Debug`.
    fn debug(o: &ProofOptions) -> String {
        format!("{o:?}")
    }

    /// The default profile's chain at the block's tallest stack: Q 229 at 18
    /// query-grind bits (the default format), whatever this binary's posture.
    fn default_q_at_25() -> (usize, u8) {
        let c = multilinear::whir_chain::ChainConfig::with_security_folds(
            ZfFormat::DEFAULT.whir_log_blowup(),
            crate::zf_format::PRODUCTION_WHIR_LOG_FOLDING,
            ZfFormat::DEFAULT.whir_folds,
            25,
            128,
            ZfFormat::DEFAULT.whir_grind_bits(),
        );
        (c.num_queries, c.grind.query)
    }

    /// D-160BIT-BLAKE2B-astra §1, at a 27-variable stack with a seven-round
    /// union. Only include rounds that open positions before or at the cutoff.
    #[cfg(all(feature = "parallel", not(feature = "test-security")))]
    #[test]
    fn whir_query_profiles_match_the_design_table() {
        use crate::block_whir::BlockFormat;
        use crate::lfm::{
            last_level::ProofCompression,
            levels::{LEVEL_RATE, level_levers},
            wlfm::{WlfmLevers, WlfmRate, wlfm_config_levers},
        };
        use multilinear::{
            query_count::num_queries,
            whir_chain::{ChainConfig, RoundForm},
        };

        const VARS: usize = 27;
        let shapes = [(1, VARS)];
        let level = |rate, levers: WlfmLevers| {
            wlfm_config_levers(rate, &levers, Some(3), &shapes).expect("level config")
        };
        let final_level = |compression: ProofCompression| {
            let last = compression.last();
            level(last.rate, last.levers())
        };
        type Row<'a> = (&'a str, ChainConfig, &'a [usize], &'a [usize], &'a [usize]);
        let rows: [Row; 7] = [
            (
                "Base",
                BlockFormat::DEFAULT.chain_config(&shapes),
                &[1, 4, 5, 6],
                &[229, 57, 46, 39],
                &[294, 74, 59, 49],
            ),
            (
                "Inner",
                level(LEVEL_RATE, level_levers()),
                &[1, 4, 5, 6, 7, 8, 9],
                &[229, 57, 46, 39, 33, 29, 26],
                &[294, 74, 59, 49, 43, 37, 33],
            ),
            (
                "Final compression 1",
                final_level(ProofCompression::One),
                &[2, 4, 6, 8, 10],
                &[114, 57, 39, 29, 24],
                &[147, 74, 49, 37, 30],
            ),
            (
                "Final compression 2",
                final_level(ProofCompression::Two),
                &[2, 4, 6, 8, 10],
                &[114, 57, 39, 29, 24],
                &[147, 74, 49, 37, 30],
            ),
            // Under `security-160` compression 3 takes compression 2's last
            // level (`last_level::SEC160_WIDE_C3`): blowup 4, its counts.
            if crate::lfm::last_level::SEC160_WIDE_C3 {
                (
                    "Final compression 3",
                    final_level(ProofCompression::Three),
                    &[2, 4, 6, 8, 10],
                    &[114, 57, 39, 29, 24],
                    &[147, 74, 49, 37, 30],
                )
            } else {
                (
                    "Final compression 3",
                    final_level(ProofCompression::Three),
                    &[3, 5, 7, 9, 11],
                    &[76, 46, 33, 26, 22],
                    &[98, 59, 43, 33, 28],
                )
            },
            (
                "Final compression 4",
                final_level(ProofCompression::Four),
                &[4, 6, 8, 10, 12],
                &[57, 39, 29, 24, 20],
                &[74, 49, 37, 30, 26],
            ),
            // The narrow blowup-8 wrap in every build: the 128-bit build's
            // compression 3 counts.
            (
                "Final compression 5",
                final_level(ProofCompression::Five),
                &[3, 5, 7, 9, 11],
                &[76, 46, 33, 26, 22],
                &[98, 59, 43, 33, 28],
            ),
        ];
        let active_target = if cfg!(feature = "security-160") {
            160
        } else {
            128
        };
        for (name, config, rates, q128, q160) in rows {
            let RoundForm::Whir(rounds) = config.format.rounds else {
                panic!("{name} has no round form");
            };
            assert_eq!(rounds.security_bits(), active_target, "{name} target");
            assert_eq!(rounds.union_rounds(), 7, "{name} round union");
            assert_eq!(config.grind.query, 18, "{name} query grind");
            let openings = config
                .final_round(VARS)
                .map_or(config.rounds(VARS), |(r, _)| r + 1);
            assert_eq!(
                &config.round_log_blowups(VARS)[..openings],
                rates,
                "{name} rates"
            );
            for (target, expected) in [(128, q128), (160, q160)] {
                let profile = if target == active_target {
                    config
                } else {
                    let mut alternative = config
                        .with_whir_rounds(rounds.shrink(), target, VARS)
                        .expect("same round schedule");
                    alternative.num_queries = num_queries(
                        config.log_blowup,
                        rounds.union_rounds(),
                        target,
                        config.grind.query,
                    );
                    alternative
                };
                let queries = profile.round_queries(VARS);
                println!(
                    "{name} · rates {rates:?} · T={target} · {:?}",
                    &queries[..openings]
                );
                assert_eq!(&queries[..openings], expected, "{name} at T={target}");
            }
        }
        // The legacy blowup-4 W-LFM entry has its own 128-bit-era pin.
        let legacy = wlfm_config_levers(WlfmRate::Four, &level_levers(), None, &shapes)
            .expect("legacy blowup-4 config");
        assert_eq!(
            legacy.num_queries,
            if active_target == 160 { 147 } else { 141 }
        );
    }

    /// ★ A published block file carries one host-checked proof, the last
    /// level's W-LFM (`levels::verify_levels_with_points` → `wlfm::verify_wlfm`);
    /// the levels below it and the base WHIR proof are checked inside the
    /// programs the verifier derives. None is a FRI proof: no FRI prover or
    /// verifier is linked, so the STARK presets' counts and grinds
    /// ([`crate::lfm::proof::block_base_options_under`]'s 110 / 20, the
    /// test-only wrap's 112 / 20), which `security-160` leaves at their
    /// 128-bit values, size nothing a file contains.
    ///
    /// The census: no FRI proof type or entry point in the crates a prover or
    /// verifier links, and the FRI option fields named only at the pinned
    /// sites (the presets, the AIR cache key, the test posture, test-only
    /// code). A new read is a FRI component: resize it under `security-160`
    /// before re-pinning. Under `security-160`, every WHIR chain kind a file
    /// holds (the base, the inner levels, the last level of every
    /// compression) is then checked at T = 160 with the 18-bit query grind,
    /// its round-0 count the rule's.
    #[cfg(all(feature = "parallel", not(feature = "test-security")))]
    #[test]
    fn a_published_file_has_no_fri_component() {
        use std::collections::BTreeMap;
        use std::path::{Path, PathBuf};

        // Spelled apart, so this file's count is its sites', not this test's.
        let fields = [
            concat!("fri_", "number_of_queries"),
            concat!("fri_", "final_poly_log_degree"),
        ];
        let entries = [
            concat!("Stark", "Proof"),
            concat!("Fri", "Decommitment"),
            concat!("Fri", "CommitState"),
            concat!("fri_", "layers"),
            concat!("fri", "::"),
            concat!("mod ", "fri"),
        ];
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("a source directory") {
                let path = entry.expect("a directory entry").path();
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default()
                    .to_string();
                if path.is_dir() {
                    if name != "tests" {
                        walk(&path, out);
                    }
                } else if name.ends_with(".rs") && !name.ends_with("_tests.rs") {
                    out.push(path);
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut counts = BTreeMap::new();
        for src in [
            "prover/src",
            "crypto/stark/src",
            "crypto/multilinear/src",
            "bin/cli/src",
        ] {
            let mut files = Vec::new();
            walk(&root.join(src), &mut files);
            for path in files {
                let text = std::fs::read_to_string(&path).expect("a source file");
                let rel = path
                    .strip_prefix(&root)
                    .expect("under the workspace")
                    .to_string_lossy()
                    .replace('\\', "/");
                let mut n = 0;
                for line in text.lines() {
                    let code = line.split("//").next().unwrap_or_default();
                    for entry in entries {
                        assert!(
                            !code.contains(entry),
                            "{rel}: `{entry}` is a FRI proof component: {line}"
                        );
                    }
                    n += fields
                        .iter()
                        .map(|f| code.matches(f).count())
                        .sum::<usize>();
                }
                if n > 0 {
                    counts.insert(rel, n);
                }
            }
        }
        let pinned: BTreeMap<String, usize> = [
            ("crypto/stark/src/multilinear_table.rs", 1),
            ("crypto/stark/src/proof/options.rs", 7),
            ("prover/src/lfm/proof.rs", 2),
            ("prover/src/lfm/wlfm/test_format.rs", 1),
            ("prover/src/recursion.rs", 2),
            ("prover/src/security_posture.rs", 10),
            ("prover/src/statement.rs", 4),
            ("prover/src/table_airs.rs", 4),
            ("prover/src/zf_format.rs", 14),
        ]
        .into_iter()
        .map(|(file, n)| (file.to_string(), n))
        .collect();
        assert_eq!(
            counts, pinned,
            "a FRI option field is named at a new site: if it sizes a proof, resize it under \
             security-160, then re-pin"
        );

        #[cfg(feature = "security-160")]
        {
            use crate::block_whir::BlockFormat;
            use crate::lfm::{
                last_level::ProofCompression,
                levels::{LEVEL_RATE, levers_for},
                wlfm::wlfm_config_levers,
            };
            use multilinear::{query_count::num_queries, whir_chain::RoundForm};

            assert_eq!(crate::multilinear_prove::CHAIN_SECURITY_BITS, 160);
            for vars in [20, 25, 30] {
                let shapes = [(1, vars)];
                let base = BlockFormat::DEFAULT.chain_config(&shapes);
                // The levels' round form, as `levels::level_rounds` reads it.
                let RoundForm::Whir(form) = base.format.rounds else {
                    panic!("the base has no round form at {vars}");
                };
                let rounds = u8::try_from(form.shrink()).ok();
                let mut chains = vec![("base".to_string(), base)];
                for compression in ProofCompression::ALL {
                    let last = compression.last();
                    let inner = levers_for(last, false);
                    let own = levers_for(last, true);
                    chains.push((
                        format!("inner c{}", compression as u8),
                        wlfm_config_levers(LEVEL_RATE, &inner, rounds, &shapes)
                            .expect("an inner level's config"),
                    ));
                    chains.push((
                        format!("last c{}", compression as u8),
                        wlfm_config_levers(last.rate, &own, rounds, &shapes)
                            .expect("the last level's config"),
                    ));
                }
                for (name, chain) in chains {
                    let RoundForm::Whir(w) = chain.format.rounds else {
                        panic!("{name} at {vars} has no round form");
                    };
                    assert_eq!(w.security_bits(), 160, "{name} at {vars}: target");
                    assert_eq!(chain.grind.query, 18, "{name} at {vars}: query grind");
                    assert_eq!(
                        chain.num_queries,
                        num_queries(chain.log_blowup, w.union_rounds(), 160, chain.grind.query),
                        "{name} at {vars}: round-0 count"
                    );
                }
            }
        }
    }

    /// Without the test feature this binary uses the selected WHIR profile
    /// and the default STARK options.
    #[cfg(not(feature = "test-security"))]
    #[test]
    fn without_the_feature_the_posture_is_production() {
        // `black_box`: the constant IS what is checked (which value this build compiled).
        assert!(!std::hint::black_box(TEST_POSTURE));
        assert_eq!(name(), "production");
        assert_eq!(banner(), None);
        let security_160 = cfg!(feature = "security-160");
        let (target, queries) = if security_160 { (160, 294) } else { (128, 229) };
        assert_eq!(chain_security_bits(), target);
        assert_eq!(whir_grind_bits(18), 18);
        assert_eq!(whir_grind_bits(20), 20);
        #[cfg(feature = "parallel")]
        assert_eq!(wlfm_b4_queries(7), if security_160 { 7 } else { 141 });
        let preset = crate::recursion::Preset::Blowup4.options();
        assert_eq!(debug(&stark_options(preset.clone())), debug(&preset));

        assert_eq!(default_q_at_25(), (229, 18));
        let chain = crate::multilinear_prove::chain_config_under(&ZfFormat::DEFAULT, &[(1, 25)]);
        assert_eq!((chain.num_queries, chain.grind.query), (queries, 18));
        let format = ZfFormat {
            whir_grind_bits: 20,
            ..ZfFormat::DEFAULT
        };
        let chain = crate::multilinear_prove::chain_config_under(&format, &[(1, 25)]);
        assert_eq!(chain.grind.query, if security_160 { 18 } else { 20 });
        let wrap = crate::lfm::proof::aggregation_wrap_options_under(&ZfFormat::DEFAULT);
        assert_eq!(
            (wrap.fri_number_of_queries, wrap.grinding_factor),
            (112, 20)
        );
        let base = crate::lfm::proof::block_base_options_under(&ZfFormat::DEFAULT);
        assert_eq!(
            (base.fri_number_of_queries, base.grinding_factor),
            (110, 20)
        );
    }

    /// ★ With the feature this binary is the test posture, and the production
    /// sites build its parameters: Q 54 and 8 bits on the chains at 25
    /// variables (against 229 and 18), Q 25 and 8 bits on the LFM proofs and
    /// the STARK base (against 112 / 110 and 20); every other option is the
    /// production one.
    #[cfg(feature = "test-security")]
    #[test]
    fn with_the_feature_the_posture_is_test() {
        assert!(std::hint::black_box(TEST_POSTURE));
        assert_eq!(name(), "test");
        assert!(banner().is_some_and(|b| b.starts_with("SECURITY POSTURE: TEST ")));
        assert_eq!(chain_security_bits(), TEST_CHAIN_SECURITY_BITS);
        assert_eq!(whir_grind_bits(18), 8);
        assert_eq!(whir_grind_bits(5), 5);
        #[cfg(feature = "parallel")]
        assert_eq!(wlfm_b4_queries(7), 7);

        assert_eq!(default_q_at_25(), (229, 18));
        let chain = crate::multilinear_prove::chain_config_under(&ZfFormat::DEFAULT, &[(1, 25)]);
        assert_eq!((chain.num_queries, chain.grind.query), (54, 8));
        assert_eq!(
            (chain.grind.folding, chain.grind.ood),
            (0, 0),
            "the query grind alone"
        );

        let production_wrap = {
            let mut o = stark::proof::options::GoldilocksCubicProofOptions::with_blowup(4)
                .expect("blowup 4");
            o.fri_number_of_queries = crate::lfm::proof::LFM_QUERIES;
            o.fri_final_poly_log_degree = 8;
            ZfFormat::DEFAULT.options(o)
        };
        let wrap = crate::lfm::proof::aggregation_wrap_options_under(&ZfFormat::DEFAULT);
        assert_eq!((wrap.fri_number_of_queries, wrap.grinding_factor), (25, 8));
        assert_eq!(
            debug(&ProofOptions {
                fri_number_of_queries: production_wrap.fri_number_of_queries,
                grinding_factor: production_wrap.grinding_factor,
                ..wrap.clone()
            }),
            debug(&production_wrap),
            "the wrap options move only in Q and the grind"
        );
        let base = crate::lfm::proof::block_base_options_under(&ZfFormat::DEFAULT);
        assert_eq!((base.fri_number_of_queries, base.grinding_factor), (25, 8));
        assert_eq!(base.blowup_factor, 4);
    }

    /// A STARK option set that grinds less than the test posture's cap keeps
    /// its grind under it (and so its nonce layout); one at zero stays at zero.
    #[test]
    fn the_posture_never_raises_a_grind() {
        for g in [0u8, 1, 8, 20] {
            let o = ProofOptions {
                grinding_factor: g,
                ..crate::recursion::Preset::Blowup4.options()
            };
            let got = stark_options(o).grinding_factor;
            assert!(got <= g, "grind {g} became {got}");
            assert_eq!(
                got,
                if TEST_POSTURE {
                    g.min(TEST_GRIND_BITS)
                } else {
                    g
                }
            );
            assert!(whir_grind_bits(g) <= g);
        }
    }
    /// Generates (`prove`) or checks (`verify`) the shipped version-9 fixture
    /// (`lfm/testdata/basic-program-levels-v9.wproof`) at test security, from
    /// the ELF kept beside it, which the proof binds. Run with
    /// `LAMBDA_VM_TEST_WRAP_FIXTURE=<path> LAMBDA_VM_TEST_WRAP_FIXTURE_ACTION=prove`,
    /// `DEFAULT_BLOCK_CHILD=1` (block proving runs in a test subprocess
    /// only), and `LAMBDA_VM_FIXED_TRACE_HASH=1 LAMBDA_VM_DETERMINISTIC_GRIND=1`
    /// for the shipped bytes, under `--features cuda,test-security --
    /// --ignored --exact`. In full, on a card from the repository root:
    /// `DEFAULT_BLOCK_CHILD=1 LAMBDA_VM_FIXED_TRACE_HASH=1 LAMBDA_VM_DETERMINISTIC_GRIND=1
    /// LAMBDA_VM_TEST_WRAP_FIXTURE=<path> LAMBDA_VM_TEST_WRAP_FIXTURE_ACTION=prove cargo test
    /// --release -p lambda-vm-prover --lib --features cuda,test-security -- --ignored --exact
    /// security_posture::tests::generate_default_levels_v5_test_fixture`; then copy the file to
    /// `lfm/testdata/` and move the SHA-256 pin in
    /// `the_default_levels_v5_fixture_is_pinned_to_test_security`.
    #[cfg(all(feature = "parallel", feature = "cuda", feature = "test-security"))]
    #[test]
    #[ignore = "generates or verifies the levels fixture in a fresh test-security process"]
    fn generate_default_levels_v5_test_fixture() {
        use crate::lfm::{
            last_level::ProofCompression, levels::prove_blake3_block_compression,
            levels_file::BlockLevelsFile,
        };

        assert!(std::hint::black_box(TEST_POSTURE));
        let elf = include_bytes!("lfm/testdata/basic-program.elf");
        let level = ProofCompression::One;
        let path = std::env::var_os("LAMBDA_VM_TEST_WRAP_FIXTURE").expect("fixture path");
        match std::env::var("LAMBDA_VM_TEST_WRAP_FIXTURE_ACTION").as_deref() {
            Ok("prove") => {
                let run = prove_blake3_block_compression(elf, &[], level, true)
                    .expect("prove the fixture at test security");
                let file = BlockLevelsFile::of_compression(&run, level).expect("encode proof");
                std::fs::write(path, file.to_published_bytes(level).unwrap())
                    .expect("write fixture");
            }
            Ok("verify") => {
                let bytes = std::fs::read(path).expect("read fixture");
                let (_, file) = BlockLevelsFile::from_published(&bytes, Some(level))
                    .expect("decode test-security fixture");
                file.verify_compression(elf, level)
                    .expect("verify test-security fixture");
            }
            _ => panic!("expected a fixture action of prove or verify"),
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn the_default_levels_v5_fixture_is_pinned_to_test_security() {
        use crate::lfm::{last_level::ProofCompression, levels_file::BlockLevelsFile};
        use sha2::{Digest, Sha256};

        let elf = include_bytes!("lfm/testdata/basic-program.elf");
        let bytes = include_bytes!("lfm/testdata/basic-program-levels-v9.wproof");
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            "375a6144145edfb3dd27afb3e24d21d0f1374908a028f9c8fc5b52c5025d0839"
        );
        let (level, file) = BlockLevelsFile::from_published(bytes, Some(ProofCompression::DEFAULT))
            .expect("read the default test-security fixture");
        assert_eq!(file.to_published_bytes(level).unwrap(), bytes);
        let result = file.verify_compression(elf, level);
        if TEST_POSTURE {
            result.expect("verify the test-security levels proof");
            let mut trailing = file;
            trailing.last_level.push(0);
            assert!(
                trailing
                    .verify_compression(elf, level)
                    .unwrap_err()
                    .contains("trailing bytes")
            );
        } else {
            result.expect_err("production refuses the test-security levels proof");
        }
    }

    /// Review feedback: the ordinary verifier reads no environment word. The pinned fixture's
    /// test above, run again in a child process with the retired cap-check and level-3 wrap
    /// words set, gives the same verdict (they once made the verifier derive another level-1
    /// program and refuse its own fixture).
    #[cfg(feature = "parallel")]
    #[test]
    fn the_default_levels_v5_fixture_ignores_the_environment() {
        let name =
            "security_posture::tests::the_default_levels_v5_fixture_is_pinned_to_test_security";
        let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env("ZF_CAP_MUX", "indexed")
            .env("ZF_POC_WRAP_AT3", "1")
            .output()
            .expect("the test binary runs");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "the fixture's verdict moved with the environment:\n{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[cfg(all(feature = "parallel", feature = "test-security"))]
    fn published_fixture() -> (&'static [u8], crate::lfm::levels_file::BlockLevelsFile) {
        use crate::lfm::{last_level::ProofCompression, levels_file::BlockLevelsFile};
        let elf = include_bytes!("lfm/testdata/basic-program.elf");
        let bytes = include_bytes!("lfm/testdata/basic-program-levels-v9.wproof");
        let (_, file) = BlockLevelsFile::from_published(bytes, Some(ProofCompression::One))
            .expect("the shipped profile-1 file");
        (elf, file)
    }

    #[cfg(all(feature = "parallel", feature = "test-security"))]
    #[test]
    fn v5_refuses_a_changed_level_one_point() {
        use crate::lfm::last_level::{
            LAST_FILE_HEADER, ProofCompression, put_group_point_sets, take_group_point_sets,
        };
        use crate::tables::types::FEE;

        let (elf, mut file) = published_fixture();
        let (mut points, body) = take_group_point_sets(&file.last_level[LAST_FILE_HEADER..], 1, 1)
            .expect("profile 1 carries one point set");
        points[0][0][0] += FEE::one();
        let mut edited = file.last_level[..LAST_FILE_HEADER].to_vec();
        put_group_point_sets(&mut edited, &points).unwrap();
        edited.extend_from_slice(body);
        file.last_level = edited;
        let err = file
            .verify_compression(elf, ProofCompression::One)
            .unwrap_err();
        assert!(err.contains("the last level does not verify"), "{err}");
    }

    #[cfg(all(feature = "parallel", feature = "test-security"))]
    #[test]
    fn v5_refuses_a_duplicated_or_dropped_point_set() {
        use crate::lfm::last_level::{
            LAST_FILE_HEADER, ProofCompression, put_group_point_sets, take_group_point_sets,
        };

        let (elf, mut file) = published_fixture();
        let (mut points, body) = take_group_point_sets(&file.last_level[LAST_FILE_HEADER..], 1, 1)
            .expect("profile 1 carries one point set");
        points.push(points[0].clone());
        let mut edited = file.last_level[..LAST_FILE_HEADER].to_vec();
        put_group_point_sets(&mut edited, &points).unwrap();
        edited.extend_from_slice(body);
        file.last_level = edited;
        let err = file
            .verify_compression(elf, ProofCompression::One)
            .unwrap_err();
        assert!(
            err.contains("the chain has 1 digested levels, file carries 2"),
            "{err}"
        );

        // The one point set dropped: the reader needs at least one.
        let (_, mut file) = published_fixture();
        let (_, body) = take_group_point_sets(&file.last_level[LAST_FILE_HEADER..], 1, 1)
            .expect("profile 1 carries one point set");
        let mut edited = file.last_level[..LAST_FILE_HEADER].to_vec();
        put_group_point_sets(&mut edited, &[]).unwrap();
        edited.extend_from_slice(body);
        file.last_level = edited;
        let err = file
            .verify_compression(elf, ProofCompression::One)
            .unwrap_err();
        assert!(
            err.contains("file carries 0 group-point sets, expected at least 1"),
            "{err}"
        );
    }

    #[cfg(all(feature = "parallel", feature = "test-security"))]
    #[test]
    fn v5_binds_the_proof_to_the_compression_parameters() {
        use crate::lfm::{
            last_level::{LAST_FILE_VERSION_COMPRESSION, ProofCompression, compression_file_parts},
            levels_file::BlockLevelsFile,
        };

        let (elf, file) = published_fixture();
        for level in [
            ProofCompression::Two,
            ProofCompression::Three,
            ProofCompression::Four,
            ProofCompression::Five,
        ] {
            let mut relabelled = file.clone();
            relabelled.last_level[5] = level.code();
            let bytes = relabelled.to_published_bytes(level).unwrap();
            let (actual, relabelled) =
                BlockLevelsFile::from_published(&bytes, Some(level)).unwrap();
            compression_file_parts(&relabelled.last_level, level, LAST_FILE_VERSION_COMPRESSION)
                .expect("both headers carry the expected profile");
            let verdict = relabelled.verify_compression(elf, actual);
            if level == ProofCompression::Two {
                verdict
                    .expect("this fixture fits the same two-level layout under profiles 1 and 2");
            } else {
                let err = verdict.expect_err("the final proof is for profile 1");
                assert!(
                    !err.contains("compression level") && !err.contains("LVLF"),
                    "{err}"
                );
                println!("v5 profile 1 relabelled as {level}: {err}");
            }
        }
    }

    #[cfg(all(feature = "parallel", feature = "test-security"))]
    #[test]
    fn v5_refuses_a_tampered_merkle_path() {
        use crate::lfm::{last_level::ProofCompression, wire::take_first_tight_path_offset};

        let (elf, mut file) = published_fixture();
        take_first_tight_path_offset();
        file.verify_compression(elf, ProofCompression::One)
            .expect("control proof");
        let path = take_first_tight_path_offset().expect("a tight path with siblings");
        let (body_len, _) = file.tight_body_sizes().unwrap();
        let offset = file.last_level.len() - body_len + path;
        assert_eq!(
            file.last_level[offset] & 1,
            0,
            "the first sibling is a literal"
        );
        file.last_level[offset] |= 1;
        let err = file
            .verify_compression(elf, ProofCompression::One)
            .unwrap_err();
        assert!(
            err.contains("reference to sibling") || err.contains("varint"),
            "{err}"
        );
    }

    #[cfg(all(feature = "parallel", feature = "test-security"))]
    #[test]
    fn range_83_refuses_a_v5_proof_with_an_empty_map() {
        use crate::lfm::{
            last_level::{CLUSTER_COMPRESSION_FILE_VERSION, LAST_FILE_HEADER, ProofCompression},
            levels_file::BlockLevelsFile,
        };

        let (elf, mut file) = published_fixture();
        file.last_level[4] = CLUSTER_COMPRESSION_FILE_VERSION;
        file.last_level.insert(LAST_FILE_HEADER, 0);
        let level = ProofCompression::One;
        let bytes = BlockLevelsFile::write_published(
            &file.statement,
            &file.last_level,
            level,
            CLUSTER_COMPRESSION_FILE_VERSION,
        )
        .unwrap();
        let (_, range) = BlockLevelsFile::from_range_published(&bytes, Some(level)).unwrap();
        let err = range.verify_range_compression(elf, level).unwrap_err();
        assert!(err.contains("nonempty leaf map"), "{err}");
    }
}
