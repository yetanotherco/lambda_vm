//! Laptop gates for the last level's own format ([`super::last_level`]):
//! the knobs' words, today's levers when they are off, the chain config the
//! levers give under the WHIR round form, and the lean BLAKE3 fixture proved
//! and verified under each lever, with the refusals that show what binds it.

use multilinear::whir_chain::{FinalPoly, RoundForm, WhirFolds, check_round_form};
use stark::multilinear_table::batched::VerifierChecks;

use super::b3l_wlfm_tests::{honest, program};
use super::hash::HasherKind;
use super::last_level::{
    LAST_FINAL_MEASURED, LAST_FIRST_FOLD_MEASURED, LastLevel, LastLevelKnobs, evaluated_word,
    final_word, first_fold_word, last_level_knobs,
};
use super::levels::{LevelStop, MAX_LEVELS, is_last_level, level_levers, levers_for};
use super::wire::WireFormat;
use super::wlfm::{
    StackPlace, WlfmBuild, WlfmLevers, WlfmPrep, WlfmProof, WlfmRate, execute_and_fill,
    first_fold_schedule, prepare_wlfm_rounds, prove_wlfm, prove_wlfm_traces, verify_wlfm,
    verify_wlfm_with, wlfm_config_levers, wlfm_config_rounds, wlfm_config_under,
};
use crate::tables::types::FE;

const HASHER: HasherKind = HasherKind::Poseidon1W16;

/// The levels' round form at the BLAKE3 base's default shrink.
const SHRINK: u8 = 3;

/// Every lever of the last level on, at the measured settings: the BLAKE3
/// levels' pinned format.
const ALL_ON: LastLevel = LastLevel::ON;

/// Each lever alone, then all of them.
fn settings() -> Vec<(&'static str, LastLevel)> {
    vec![
        (
            "evaluated",
            LastLevel {
                evaluated: true,
                ..LastLevel::OFF
            },
        ),
        (
            "first fold 4",
            LastLevel {
                first_fold: Some(LAST_FIRST_FOLD_MEASURED),
                ..LastLevel::OFF
            },
        ),
        (
            "final 9",
            LastLevel {
                final_poly: FinalPoly::Vars(LAST_FINAL_MEASURED),
                ..LastLevel::OFF
            },
        ),
        ("all", ALL_ON),
    ]
}

// =============================================================================
// The knobs
// =============================================================================

/// Each knob's word: unset or empty is the family's pinned value, each
/// knob's own off- and on-words are taken, and anything else is refused
/// rather than read as either.
#[test]
fn the_last_level_knobs_read_their_words_and_refuse_the_rest() {
    let unset = last_level_knobs(None, None, None, None, None).expect("unset");
    assert_eq!(unset, LastLevelKnobs::default());
    assert_eq!(
        last_level_knobs(Some(""), Some(" "), Some(""), Some(""), Some(" ")),
        Ok(unset),
        "empty is unset"
    );
    assert_eq!(evaluated_word(Some(" 1 ")), Ok(Some(true)));
    assert_eq!(evaluated_word(Some("on")), Ok(Some(true)));
    assert_eq!(evaluated_word(Some("0")), Ok(Some(false)));
    assert_eq!(evaluated_word(Some("OFF")), Ok(Some(false)));
    assert!(evaluated_word(Some("yes")).is_err());
    assert_eq!(first_fold_word(Some("4")), Ok(Some(Some(4))));
    assert_eq!(first_fold_word(Some("OFF")), Ok(Some(None)));
    // Every level's first fold under its own name is every level's format.
    assert_eq!(first_fold_word(Some("6")), Ok(Some(None)));
    // Only the measured width is taken until another is tested.
    for bad in ["0", "1", "2", "3", "5", "7", "four", "-1"] {
        assert!(first_fold_word(Some(bad)).is_err(), "{bad}");
    }
    assert_eq!(final_word(Some("9")), Ok(Some(FinalPoly::Vars(9))));
    assert_eq!(final_word(Some("0")), Ok(Some(FinalPoly::Off)));
    assert_eq!(final_word(Some("off")), Ok(Some(FinalPoly::Off)));
    for bad in ["1", "6", "8", "10", "11", "nine", "-3"] {
        assert!(final_word(Some(bad)).is_err(), "{bad}");
    }
    let on = last_level_knobs(Some("1"), Some("4"), Some("9"), None, None).expect("on");
    let off = last_level_knobs(Some("0"), Some("off"), Some("off"), None, None).expect("off");
    {
        assert_eq!(on.resolve(), ALL_ON, "BLAKE3");
        assert_eq!(off.resolve(), LastLevel::OFF, "BLAKE3");
    }
}

#[test]
#[cfg(not(feature = "test-security"))]
fn rate_eight_shrink_two_pins_the_final_chain() {
    use crate::tables::types::GoldilocksField;
    use math::field::traits::IsFFTField;
    use multilinear::Error;
    use multilinear::whir_chain::{check_index_domain, check_round_form_union};

    let last = LastLevel {
        rate: WlfmRate::Eight,
        shrink: Some(2),
        ..ALL_ON
    };
    let shapes = [(32, 22)];
    let levers = last.levers();
    let config = wlfm_config_levers(last.rate, &levers, Some(3), &shapes).expect("wrap config");
    assert_eq!(config.format.stack.get(), 27);
    assert_eq!(config.log_blowup, 3);
    assert_eq!(config.grind.query, 18);
    assert_eq!(config.schedule(27), [4, 4, 4, 4, 4, 4, 3]);
    assert_eq!(config.fold_word(), 0x8000_fa91_8007_0004);
    let configured = config.round_queries(27);
    assert_eq!(configured, [76, 46, 33, 26, 22, 19, 17]);
    let (final_round, remaining) = config.final_round(27).expect("final polynomial");
    assert_eq!((final_round, remaining), (4, 7));
    let mut opened = configured;
    opened[final_round + 1..].fill(0);
    assert_eq!(opened, [76, 46, 33, 26, 22, 0, 0]);

    check_round_form(&config).expect("calculator count");
    let changed = multilinear::whir_chain::ChainConfig {
        num_queries: config.num_queries - 1,
        ..config
    };
    assert!(matches!(
        check_round_form(&changed),
        Err(Error::RoundFormTarget {
            expected: 76,
            got: 75
        })
    ));
    check_round_form_union(&config, 27).expect("seven rounds");
    assert!(matches!(
        check_round_form_union(&config, 29),
        Err(Error::RoundFormUnion {
            rounds: 8,
            union: 7
        })
    ));

    let two_adicity = GoldilocksField::TWO_ADICITY as usize;
    assert_eq!(two_adicity, 32);
    check_index_domain(27, 2, config.log_blowup, two_adicity).expect("four polynomials fit");
    assert!(check_index_domain(27, 3, config.log_blowup, two_adicity).is_err());
}

#[test]
fn the_last_level_rate_and_shrink_knobs_require_host_verification() {
    use super::last_level::{blowup_word, shrink_word};

    assert_eq!(blowup_word(Some("2")), Ok(Some(WlfmRate::Two)));
    assert_eq!(blowup_word(Some("4")), Ok(Some(WlfmRate::Four)));
    assert_eq!(blowup_word(Some("8")), Ok(Some(WlfmRate::Eight)));
    assert!(blowup_word(Some("16")).is_err());
    assert_eq!(shrink_word(Some("3")), Ok(Some(None)));
    assert_eq!(shrink_word(Some("2")), Ok(Some(Some(2))));
    assert!(shrink_word(Some("1")).is_err());
    let baseline = last_level_knobs(None, None, None, Some("2"), Some("3")).expect("baseline");
    assert_eq!(baseline.resolve(), ALL_ON);

    let shapes = [(32, 22)];
    for prep in [WlfmPrep::Stacked, WlfmPrep::Digested] {
        let levers = WlfmLevers {
            prep,
            ..level_levers()
        };
        let shrink = WlfmLevers {
            shrink: Some(2),
            ..levers
        };
        let err = wlfm_config_levers(WlfmRate::Two, &shrink, Some(3), &shapes)
            .expect_err("a parent verifies this level");
        assert!(err.contains("requires a host-verified level"), "{err}");
        let err = wlfm_config_levers(WlfmRate::Eight, &levers, Some(3), &shapes)
            .expect_err("blowup 8 belongs to the host-verified level");
        assert!(err.contains("requires a host-verified level"), "{err}");
    }
}

/// With every knob unset the BLAKE3 last level takes every pinned lever.
#[test]
fn the_pinned_last_level_enables_every_lever() {
    assert_eq!(LastLevel::pinned(), ALL_ON);

    let unset = LastLevelKnobs::default();
    assert_eq!(unset.resolve(), ALL_ON);

    let knobs = |e, f, l| last_level_knobs(e, f, l, None, None).expect("words");
    let b3 = |e, f, l| knobs(e, f, l).resolve();
    assert_eq!(
        b3(Some("0"), None, None),
        LastLevel {
            evaluated: false,
            ..ALL_ON
        }
    );
    assert_eq!(
        b3(None, Some("off"), None),
        LastLevel {
            first_fold: None,
            ..ALL_ON
        }
    );
    assert_eq!(
        b3(None, None, Some("off")),
        LastLevel {
            final_poly: FinalPoly::Off,
            ..ALL_ON
        }
    );
}

/// ★ EVERY LEVER OFF is every level's levers, so turning the knobs off
/// gives the last level the format every level proves under; and a level
/// that is not the last proves under every level's levers whatever the
/// last level's format.
#[test]
fn the_off_last_level_is_every_levels_levers() {
    {
        assert_eq!(LastLevel::OFF.levers(), level_levers());
        assert_eq!(levers_for(LastLevel::OFF, true), level_levers());
        for (_, last) in settings() {
            assert_eq!(levers_for(last, false), level_levers());
        }
        assert_eq!(levers_for(LastLevel::pinned(), false), level_levers());
        let on = ALL_ON.levers();
        assert_eq!(on.prep, WlfmPrep::Evaluated);
        assert_eq!(on.first_fold, Some(4));
        assert_eq!(on.final_poly, FinalPoly::Vars(9));
        assert_eq!((on.fold, on.grind), (None, None));
    }
}

/// Only a format proved end to end is taken: every lever off, every lever
/// on and each lever alone pass; the three two-lever mixes the knobs can
/// reach are refused, by the check, by the preparation it guards and by the
/// pinned verifier's body.
#[test]
fn a_two_lever_last_level_is_refused_until_it_is_tested() {
    use super::levels::check_last_level_format;
    for (name, last) in settings() {
        assert!(last.is_tested(), "{name}");
    }
    assert!(LastLevel::OFF.is_tested());
    let mixes = [
        LastLevel {
            evaluated: false,
            ..ALL_ON
        },
        LastLevel {
            first_fold: None,
            ..ALL_ON
        },
        LastLevel {
            final_poly: FinalPoly::Off,
            ..ALL_ON
        },
    ];
    for mix in mixes {
        assert!(!mix.is_tested(), "{mix}");
        let e = check_last_level_format(mix).expect_err("a mix");
        assert!(e.contains("not been proved end to end"), "{e}");
        let refused = super::levels::prepare_as_level(LevelStop::Levels(2), 2, mix, |_| {
            panic!("nothing is prepared under a refused format")
        })
        .err()
        .expect("refused before any preparation");
        assert!(refused.contains("not been proved end to end"), "{refused}");
    }
    let src = include_str!("levels.rs");
    let at = src
        .find("fn verify_blake3_block_compression_using(")
        .expect("the published file's verifier");
    let body = &src[at..at + src[at..].find("\n}\n").expect("its end")];
    assert!(
        body.contains("check_last_level_format(last)?;"),
        "the published file's verifier refuses an untested profile's last level"
    );
}

/// Which level is the last: by its index under `Levels`, by its group count
/// under `Groups`, and at [`MAX_LEVELS`] at the latest.
#[test]
fn the_last_level_is_the_stops() {
    assert!(!is_last_level(LevelStop::Levels(2), 1, 9));
    assert!(is_last_level(LevelStop::Levels(2), 2, 9));
    assert!(is_last_level(LevelStop::Levels(3), 3, 1));
    assert!(!is_last_level(LevelStop::Levels(3), 2, 1));
    assert!(is_last_level(LevelStop::Levels(0), 1, 9), "a chain of one");
    assert!(!is_last_level(LevelStop::Groups(1), 1, 2));
    assert!(is_last_level(LevelStop::Groups(1), 2, 1));
    assert!(is_last_level(LevelStop::Groups(1), MAX_LEVELS, 5));
}

#[test]
fn a_wrap_that_never_fits_is_refused_at_level_eight() {
    use super::builder::LfmBuilder;
    use super::compiler::compile;
    use super::last_level::ProofCompression;
    use super::levels::{build_level_shape, prepare_level_program};
    use super::wlfm::{ProgramRows, test_format};

    let _stack = test_format::set_stack_log(12);
    let builder = LfmBuilder::new().with_b3_lean(true);
    // A bound chain's level 1 takes its send counts as witness (design B1): its program reserves
    // the sink at address 0, as the leaf builder's does.
    let mut builder = if super::levels::level1_witness_mult_on() {
        builder.with_witness_mult()
    } else {
        builder
    };
    let arena = builder.declare_arena(1);
    let mut value = builder.hint_felt(arena, 0);
    let step = builder.felt_const(FE::one());
    for _ in 0..4096 {
        value = builder.add(value, step);
    }
    builder.public(value.as_cell());
    let program = compile(builder.finish());
    let rows = ProgramRows::of(&program);
    let bound = Some([0; multilinear::whir_hash::WHIR_DIGEST_BYTES]);

    // Give every candidate the same unfit layout. Both preparation paths
    // can build the digested levels at the same rate, then must refuse the
    // eighth candidate under the profile's own stop (compression 3's is
    // three polynomials in the 160-bit build, `SEC160_WIDE_C3`).
    for profile in [ProofCompression::Two, ProofCompression::Three] {
        let stop = profile.stop();
        let last = profile.last();
        let LevelStop::Wrap { polys } = stop else {
            panic!("compression {profile} wraps")
        };
        for index in 1..=MAX_LEVELS {
            let at = (stop, index);
            let prover = prepare_level_program(&program, Some(SHRINK), at, last, bound)
                .map(|pre| (pre.artifacts().prep, pre.artifacts().rate));
            let verifier = build_level_shape(&rows, Some(SHRINK), at, last, bound)
                .map(|build| (build.artifacts.prep, build.artifacts.rate));
            for (path, result) in [("prover", prover), ("verifier", verifier)] {
                if index < MAX_LEVELS {
                    assert_eq!(
                        result,
                        Ok((WlfmPrep::Digested, super::levels::LEVEL_RATE)),
                        "{path} level {index} of compression {profile}"
                    );
                } else {
                    let want = format!("no wrap of at most {polys} polynomials in 8 levels");
                    assert_eq!(
                        result.as_ref().err(),
                        Some(&want),
                        "{path} level {index} of compression {profile}"
                    );
                }
            }
        }
    }
}

/// ★ Compression 3's stop and last level are one rule of the build
/// ([`ProofCompression::stop`], [`ProofCompression::last`]), read by the
/// prover's chain and the verifier's derivation alike: under `security-160`
/// a wrap of three polynomials at compression 2's blowup-4 last level, else
/// today's two at blowup 8 with the 2^30 argue bin. The other profiles do
/// not move. The last level's round-0 count is the query rule's at its own
/// blowup and target, not a pin.
#[test]
fn compression_three_wraps_by_the_build_rule() {
    use super::last_level::{ProofCompression, SEC160_C3_WRAP_POLYS, SEC160_WIDE_C3};

    let c3 = ProofCompression::Three;
    for other in [ProofCompression::Two, ProofCompression::Four] {
        assert_eq!(other.stop(), LevelStop::Wrap { polys: 2 }, "{other}");
    }
    assert_eq!(ProofCompression::Two.last().rate, WlfmRate::Four);
    assert_eq!(ProofCompression::Four.last().rate, WlfmRate::Sixteen);
    if SEC160_WIDE_C3 {
        assert_eq!(
            c3.stop(),
            LevelStop::Wrap {
                polys: SEC160_C3_WRAP_POLYS
            }
        );
        assert_eq!(SEC160_C3_WRAP_POLYS, 3);
        assert_eq!(c3.last(), ProofCompression::Two.last());
    } else {
        assert_eq!(c3.stop(), LevelStop::Wrap { polys: 2 });
        assert_eq!(c3.last().rate, WlfmRate::Eight);
        assert_eq!(c3.last().argue_bin, Some(30));
    }
    assert!(c3.last().is_tested(), "{}", c3.last());
    let last = c3.last();
    let config = wlfm_config_levers(last.rate, &last.levers(), Some(SHRINK), &PRODUCTION_SHAPES)
        .expect("compression 3's last level config");
    assert_eq!(
        config.log_blowup,
        last.rate.factor().trailing_zeros() as usize
    );
    let RoundForm::Whir(w) = config.format.rounds else {
        panic!("the last level is under the round form")
    };
    assert_eq!(
        config.num_queries,
        multilinear::query_count::num_queries(
            config.log_blowup,
            w.union_rounds(),
            w.security_bits(),
            config.grind.query,
        ),
        "the last level's round-0 count is the rule's at its blowup"
    );
    assert_eq!(
        w.security_bits(),
        crate::security_posture::chain_security_bits()
    );
}

/// ★ Compression 5 is the narrow blowup-8 wrap in every build: a stop of at
/// most two polynomials, blowup 8, shrink 2 and the 2^30 argue bin, the
/// 128-bit build's compression 3 (so under `security-160` it is not
/// compression 3, which wraps three at blowup 4). The prover's chain and the
/// verifier's derivation both read [`ProofCompression::stop`] and
/// [`ProofCompression::last`]; the file header names it by code 5 and the
/// round-0 count is the query rule's at blowup 8 and the build's target.
#[test]
fn compression_five_is_the_narrow_blowup_eight_wrap() {
    use super::last_level::{ProofCompression, SEC160_WIDE_C3};

    let c5 = ProofCompression::Five;
    assert_eq!(c5.code(), 5);
    assert_eq!(ProofCompression::from_compression_code(5), Ok(c5));
    assert_eq!("5".parse::<ProofCompression>(), Ok(c5));
    // Code 6 is c5w3 on the fixed route of the 160-bit build only (review R-160-C5W3 F1/F3): an
    // ordinary or range header refuses it in every build, by name where it exists.
    assert!(ProofCompression::from_compression_code(6).is_err());
    if SEC160_WIDE_C3 {
        let e = ProofCompression::from_compression_code(6).unwrap_err();
        assert!(e.contains("fixed route's own"), "{e}");
        assert_eq!(
            ProofCompression::from_fixed_compression_code(6),
            Ok(ProofCompression::FiveWide)
        );
    } else {
        assert!(ProofCompression::from_fixed_compression_code(6).is_err());
    }
    assert!(ProofCompression::from_fixed_compression_code(7).is_err());
    assert_eq!(c5.stop(), LevelStop::Wrap { polys: 2 });
    let last = c5.last();
    assert_eq!(last.rate, WlfmRate::Eight);
    assert_eq!(last.shrink, Some(2));
    assert_eq!(last.argue_bin, Some(30));
    assert_eq!(
        (last.evaluated, last.first_fold, last.final_poly),
        (
            LastLevel::ON.evaluated,
            LastLevel::ON.first_fold,
            LastLevel::ON.final_poly
        )
    );
    assert!(last.is_tested(), "{last}");
    let c3 = ProofCompression::Three;
    if SEC160_WIDE_C3 {
        assert_ne!((c5.stop(), c5.last()), (c3.stop(), c3.last()));
    } else if let Some(bits) = crate::lfm::last_level::W_LAST_GRIND {
        // Design B's release builds: compression 3's last level (design W's) has its own query
        // grind, the one difference.
        let w = LastLevel {
            grind: Some(bits),
            ..c5.last()
        };
        assert_eq!((c5.stop(), w), (c3.stop(), c3.last()));
    } else {
        assert_eq!((c5.stop(), c5.last()), (c3.stop(), c3.last()));
    }
    let config = wlfm_config_levers(last.rate, &last.levers(), Some(SHRINK), &PRODUCTION_SHAPES)
        .expect("compression 5's last level config");
    assert_eq!(config.log_blowup, 3);
    let RoundForm::Whir(w) = config.format.rounds else {
        panic!("the last level is under the round form")
    };
    assert_eq!(
        w.security_bits(),
        crate::security_posture::chain_security_bits()
    );
    assert_eq!(
        config.num_queries,
        multilinear::query_count::num_queries(
            3,
            w.union_rounds(),
            w.security_bits(),
            config.grind.query
        ),
    );
    // The design table's round-0 counts at blowup 8 (D-160BIT-BLAKE2B-astra §1).
    let pinned = match (w.security_bits(), config.grind.query) {
        (160, 18) => Some(98),
        (128, 18) => Some(76),
        _ => None,
    };
    if let Some(pinned) = pinned {
        assert_eq!(config.num_queries, pinned, "round-0 count at blowup 8");
    }
}

// =============================================================================
// The chain config
// =============================================================================

/// Shapes whose tallest stacked polynomial is 2^27, as a level's group:
/// one table of 16 columns at 2^23 (`one_stack` 23 + 4).
const PRODUCTION_SHAPES: [(usize, usize); 2] = [(16, 23), (8, 20)];

/// ★ The chain config under the last level's levers, against today's:
/// - off, the config is today's, byte for byte (the same fold word, count and
///   format), with or without the round form;
/// - a first fold of 4 is the uniform schedule; 5 is `First(5)`; 0 and 7 are
///   refused;
/// - under the round form, a first fold and a final polynomial are taken and
///   the host's checks hold the count to the rule at the union the stamped
///   schedule gives, while a stamped later fold stays refused, alone or with
///   a first fold;
/// - at the production height (2^27) the counts are the ones the size model
///   priced: round 0 keeps 229, the later rounds 114, 76, 57, 46 to the final
///   round 4 (7 variables left) under first fold 4, shrink 3, final 9.
#[test]
fn the_last_levels_levers_give_a_sized_round_form_config() {
    let shapes = PRODUCTION_SHAPES;
    let today = wlfm_config_rounds(WlfmRate::Two, FinalPoly::Off, None, None, None, &shapes)
        .expect("today's");
    let off = wlfm_config_levers(WlfmRate::Two, &WlfmLevers::DEFAULT, None, &shapes)
        .expect("the default levers");
    assert_eq!(off, today, "default-off is today's config");
    assert_eq!(
        off,
        wlfm_config_under(WlfmRate::Two, FinalPoly::Off, None, None, &shapes)
    );
    let today_w = wlfm_config_rounds(
        WlfmRate::Two,
        FinalPoly::Off,
        None,
        None,
        Some(SHRINK),
        &shapes,
    )
    .expect("today's round form");
    let off_w = wlfm_config_levers(WlfmRate::Two, &WlfmLevers::DEFAULT, Some(SHRINK), &shapes)
        .expect("the default levers under the round form");
    assert_eq!(off_w, today_w, "default-off is today's round-form config");
    assert_eq!(off_w.fold_word(), today_w.fold_word());

    assert_eq!(first_fold_schedule(4), Ok(WhirFolds::Uniform));
    assert!(matches!(first_fold_schedule(5), Ok(WhirFolds::First(k)) if k.get() == 5));
    assert!(first_fold_schedule(0).is_err());
    assert!(first_fold_schedule(7).is_err());

    let levers = ALL_ON.levers();
    let on = wlfm_config_levers(WlfmRate::Two, &levers, Some(SHRINK), &shapes)
        .expect("the last level's config");
    check_round_form(&on).expect("the host's count check");
    let RoundForm::Whir(w) = on.format.rounds else {
        panic!("the round form")
    };
    let tallest = 27;
    let union = (1..=tallest).map(|m| on.rounds(m)).max().expect("rounds");
    assert_eq!(
        w.union_rounds(),
        union,
        "the union over the stamped schedule"
    );
    assert_eq!(on.schedule(tallest), vec![4, 4, 4, 4, 4, 4, 3]);
    assert_eq!(today_w.schedule(tallest), vec![6, 4, 4, 4, 4, 4, 1]);
    assert_eq!(on.final_round(tallest), Some((4, 7)));
    let queries = on.round_queries(tallest);
    println!(
        "LAST LEVEL COUNTS at 2^{tallest}: today {:?} · last level {queries:?} · union {union}",
        today_w.round_queries(tallest)
    );
    assert_eq!(
        on.num_queries, today_w.num_queries,
        "round 0 keeps its count"
    );
    let expected = if crate::security_posture::TEST_POSTURE {
        [55, 28, 19, 14, 11, 10, 8]
    } else {
        [229, 114, 76, 57, 46, 39, 33]
    };
    assert_eq!(on.num_queries, expected[0]);
    assert_eq!(queries, expected, "all seven counts");
    assert_ne!(
        on.fold_word(),
        today_w.fold_word(),
        "the statement binds it"
    );

    // Each lever alone under the round form: taken and checked.
    for (name, last) in settings() {
        let c = wlfm_config_levers(WlfmRate::Two, &last.levers(), Some(SHRINK), &shapes)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        check_round_form(&c).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
    // A stamped later fold stays refused under the round form, and a first
    // fold beside a later one is refused under either form.
    let stamped = WlfmLevers {
        fold: Some(5),
        ..WlfmLevers::DEFAULT
    };
    let e = wlfm_config_levers(WlfmRate::Two, &stamped, Some(SHRINK), &shapes)
        .expect_err("a stamped fold");
    assert!(e.contains("stamped fold"), "{e}");
    // A first fold at blowup 4, whose count is pinned rather than sized.
    let first = WlfmLevers {
        first_fold: Some(4),
        ..WlfmLevers::DEFAULT
    };
    let e = wlfm_config_levers(WlfmRate::Four, &first, None, &shapes)
        .expect_err("a first fold at blowup 4");
    assert!(e.contains("blowup 4"), "{e}");
    let both = WlfmLevers {
        fold: Some(5),
        first_fold: Some(4),
        ..WlfmLevers::DEFAULT
    };
    for rounds in [None, Some(SHRINK)] {
        let e = wlfm_config_levers(WlfmRate::Two, &both, rounds, &shapes)
            .expect_err("two schedule levers");
        assert!(e.contains("one schedule lever"), "{e}");
    }
}

/// A level's retired trees drop the levels its OWN chain config needs for
/// the card's coset plan, not the process format's: at a 2^27 stack, 8 under
/// every level's first fold of 6 and 10 under the last level's first fold of
/// 4. Skipped when `LAMBDA_VM_BLOCK_TREE_DROP_LEVELS` sets the drop.
#[test]
fn a_levels_tree_drop_follows_its_own_first_fold() {
    if std::env::var_os("LAMBDA_VM_BLOCK_TREE_DROP_LEVELS").is_some() {
        println!("SKIPPED: LAMBDA_VM_BLOCK_TREE_DROP_LEVELS sets the drop");
        return;
    }
    let shapes = PRODUCTION_SHAPES;
    let every = level_levers();
    let off =
        wlfm_config_levers(WlfmRate::Two, &every, Some(SHRINK), &shapes).expect("every level's");
    let on = wlfm_config_levers(WlfmRate::Two, &ALL_ON.levers(), Some(SHRINK), &shapes)
        .expect("the last level's");
    assert_eq!((off.format.stack.get(), on.format.stack.get()), (27, 27));
    assert_eq!(crate::block_whir::tree_drop_for_chain(&off).device, 8);
    assert_eq!(crate::block_whir::tree_drop_for_chain(&on).device, 10);
}

// =============================================================================
// The lean BLAKE3 fixture under the last level's levers
// =============================================================================

/// `program` built under the BLAKE3 family with `last`'s levers, its chains
/// under the round form, its stacks (if any) on the host.
fn build_last(program: &super::compiler::LfmProgram, last: LastLevel) -> WlfmBuild {
    prepare_wlfm_rounds(program, HASHER, WlfmRate::Two, last.levers(), Some(SHRINK))
        .and_then(|pre| pre.commit(StackPlace::Host))
        .unwrap_or_else(|e| panic!("the build under {last:?}: {e}"))
}

fn prove_last(program: &super::compiler::LfmProgram, build: &WlfmBuild) -> WlfmProof {
    prove_wlfm(program, build, &[]).unwrap_or_else(|e| panic!("the prove: {e}"))
}

fn compact(proof: &WlfmProof) -> usize {
    super::wire::encode(proof).len()
}

/// ★ The lean fixture (BLAKE3 family, round form) proves and verifies under
/// each lever of the last level alone and under all of them; each is another
/// identity; all of them are smaller than today's; a proof under one setting
/// is refused against another's artifacts; and the census's parts sum to the
/// compact total.
#[test]
fn the_lean_fixture_proves_under_each_last_level_lever() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let program = honest();
    let today = build_last(&program, LastLevel::OFF);
    assert_eq!(
        today.artifacts.program_id,
        super::wlfm::wlfm_program_id(&today.artifacts),
        "every lever off: the identity is its recomputation"
    );
    let today_proof = prove_last(&program, &today);
    verify_wlfm(&today.artifacts, &today_proof, &today_proof.public_words)
        .expect("today's proof verifies");
    assert!(!today_proof.prepared.is_empty(), "today opens its stacks");
    let base_bytes = compact(&today_proof);
    let c = super::wire::census(&today_proof);
    assert_eq!(
        c.parts.iter().map(|(_, v)| v).sum::<usize>(),
        c.compact,
        "the census adds up"
    );
    println!("LAST LEVEL FIXTURE today: {base_bytes} B · {}", c.line());
    for (name, last) in settings() {
        let build = build_last(&program, last);
        let a = &build.artifacts;
        assert_ne!(a.program_id, today.artifacts.program_id, "{name}: identity");
        // The identity a build carries is its artifacts' own: an evaluated
        // build settles it at the preparation, a stacked one at the commit.
        assert_eq!(
            a.program_id,
            super::wlfm::wlfm_program_id(a),
            "{name}: the identity is its recomputation"
        );
        let proof = prove_last(&program, &build);
        verify_wlfm(a, &proof, &proof.public_words)
            .unwrap_or_else(|e| panic!("{name}: the proof verifies: {e}"));
        assert_eq!(proof.prepared.is_empty(), last.evaluated, "{name}");
        // Across settings, both ways.
        assert!(
            verify_wlfm(&today.artifacts, &proof, &proof.public_words).is_err(),
            "{name}: refused by today's artifacts"
        );
        assert!(
            verify_wlfm(a, &today_proof, &today_proof.public_words).is_err(),
            "{name}: today's proof refused by its artifacts"
        );
        let c = super::wire::census(&proof);
        assert_eq!(c.parts.iter().map(|(_, v)| v).sum::<usize>(), c.compact);
        println!(
            "LAST LEVEL FIXTURE {name}: {} B (today {base_bytes}) · dedup {} · rkyv {} · Q {:?}",
            c.compact, c.dedup, c.rkyv, c.queries
        );
        if name == "all" || name == "evaluated" {
            assert!(c.compact < base_bytes, "{name}: smaller");
        }
        // Each encoding round-trips to the same proof, which verifies.
        for wire in [WireFormat::Compact, WireFormat::Dedup, WireFormat::Rkyv] {
            let back = match wire {
                WireFormat::Compact => super::wire::decode(&super::wire::encode(&proof)),
                WireFormat::Dedup => super::wire::decode_dedup(&super::wire::encode_dedup(&proof)),
                WireFormat::Rkyv => rkyv::to_bytes::<rkyv::rancor::Error>(&proof)
                    .map_err(|e| e.to_string())
                    .and_then(|bytes| {
                        rkyv::from_bytes::<WlfmProof, rkyv::rancor::Error>(&bytes)
                            .map_err(|e| e.to_string())
                    }),
            }
            .expect("decodes");
            assert_eq!(super::wire::encode(&back), super::wire::encode(&proof));
            verify_wlfm(a, &back, &back.public_words)
                .unwrap_or_else(|e| panic!("{name} {wire:?}: read back: {e}"));
        }
    }
}

/// Each format's file code is its own, and names it back; a setting no knob
/// gives has none, and the incompatible rate bits share no code.
#[test]
fn each_last_level_format_has_its_own_file_code() {
    let mut seen = std::collections::BTreeSet::new();
    for code in (0..64u8).filter(|code| code & (32 | 8) != (32 | 8)) {
        let format = LastLevel::from_code(code).expect("a format");
        assert_eq!(format.code(), Some(code), "{format}");
        assert!(seen.insert(format.to_string()), "{format}: one name a code");
    }
    assert_eq!(LastLevel::OFF.code(), Some(0));
    assert_eq!(ALL_ON.code(), Some(7));
    for code in [40u8, 41, 64, 0x80, u8::MAX] {
        assert_eq!(LastLevel::from_code(code), None, "{code}");
    }
    let untested = [
        LastLevel {
            first_fold: Some(5),
            ..LastLevel::OFF
        },
        LastLevel {
            final_poly: FinalPoly::Vars(8),
            ..LastLevel::OFF
        },
    ];
    for format in untested {
        assert_eq!(format.code(), None, "{format:?}");
    }
}

/// The forger's prover: `program`'s execution proved against `build`, no
/// prefix check.
fn forge(program: &super::compiler::LfmProgram, build: &WlfmBuild) -> WlfmProof {
    let filled = execute_and_fill(program, &[], HASHER).expect("the program executes");
    prove_wlfm_traces(build, filled, false).expect("the forger's prover")
}

/// ★ THE EVALUATED BINDING OF THE LEAN TABLES, under every lever of the last
/// level: a forged head instruction column (the twin program's flags,
/// proved against the honest program's artifacts) is refused, and only by
/// the verifier's own evaluation of the columns — with the preprocessed check
/// off (a mutation) the same proof verifies.
#[test]
fn a_forged_lean_head_column_is_refused_by_the_last_levels_evaluation() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let honest = honest();
    let forged = program(crypto::hash::blake3::chain::FLAGS_ONE_BLOCK as u8 ^ 0x10);
    let build = build_last(&honest, ALL_ON);
    let proof = forge(&forged, &build);
    assert!(proof.prepared.is_empty());
    let e = verify_wlfm(&build.artifacts, &proof, &proof.public_words)
        .expect_err("a forged flags column must be refused");
    println!("FORGED HEAD COLUMN: {e}");
    verify_wlfm_with(
        &build.artifacts,
        &proof,
        &proof.public_words,
        VerifierChecks {
            preprocessed: false,
            ..VerifierChecks::ALL
        },
    )
    .unwrap_or_else(|e| panic!("with the column check off the forgery verifies: {e}"));
}

/// ★ Every lean table's derived instruction columns (the round rows' and the
/// byte table's, the heads', the selects' and caps' when present) are bound
/// by the evaluation: one value of any one column changed in the verifier's
/// copy — the same check a prover with another column meets — refuses the
/// honest proof, and with the preprocessed check off (a mutation) it does
/// not. The identity is held as it was, so the check is all that moves.
#[test]
fn every_lean_tables_derived_columns_are_bound_by_the_evaluation() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let program = honest();
    let build = build_last(&program, ALL_ON);
    let proof = prove_last(&program, &build);
    let a = &build.artifacts;
    let airs = a.airs();
    let refs = airs.air_refs();
    let lean_from = refs.len() - airs.b3l.refs().len();
    let mut checked = Vec::new();
    for (t, air) in refs.iter().enumerate().skip(lean_from) {
        for c in 0..a.counts[t] {
            let mut tampered = a.clone();
            let mut values = tampered.evaluated[t][c].evals().to_vec();
            values[0] += FE::one();
            tampered.evaluated[t][c] = multilinear::mle::Mle::new(values).expect("a column");
            let name = air.name();
            assert!(
                verify_wlfm(&tampered, &proof, &proof.public_words).is_err(),
                "{name} column {c}: a changed value is refused"
            );
            verify_wlfm_with(
                &tampered,
                &proof,
                &proof.public_words,
                VerifierChecks {
                    preprocessed: false,
                    ..VerifierChecks::ALL
                },
            )
            .unwrap_or_else(|e| panic!("{name} column {c}: with the check off: {e}"));
            checked.push(format!("{name}:{c}"));
        }
    }
    println!("LEAN COLUMNS BOUND: {}", checked.join(" "));
    assert!(
        !checked.is_empty(),
        "the fixture has lean tables with prefixes"
    );
}

/// A lean program with every lean table kind: two compressions (round,
/// head and byte tables), one-output selects (the select table), two cap
/// tables and reads through them (the cap and cap-read tables), every
/// output published.
fn every_kind() -> super::compiler::LfmProgram {
    use super::builder::{B3Block, B3Cv, LfmBuilder};
    use super::edsl::WrapHash;
    let mut b = LfmBuilder::new()
        .with_wrap_hash(WrapHash::Blake3)
        .with_b3_lean(true);
    let cell = |b: &mut LfmBuilder, v: u64| b.digest_const([FE::from(v); 4]).as_cell();
    let block: [super::builder::Cell; 4] = core::array::from_fn(|i| cell(&mut b, i as u64 + 1));
    let d = b.b3_compress(B3Cv::Iv, B3Block::Lanes(block), 64, 11);
    let e = b.b3_compress(B3Cv::Words(d), B3Block::Lanes(block), 64, 3);
    let x = b.felt_const(FE::from(0b101u64));
    let bits = b.bit_dec(x, 3);
    let (l, r) = (cell(&mut b, 10), cell(&mut b, 20));
    let (a, _) = b.select(bits[0], l, r);
    let (_, c) = b.select(bits[1], l, r);
    let tree_a: Vec<super::builder::Cell> = (0..8).map(|v| cell(&mut b, 100 + v)).collect();
    let tree_b: Vec<super::builder::Cell> = (0..4).map(|v| cell(&mut b, 200 + v)).collect();
    let ha = b.cap_table(&tree_a);
    let hb = b.cap_table(&tree_b);
    let mut outs = vec![a, c, e[0], e[1]];
    for (handle, nbits, index) in [(ha, 3, 5u64), (ha, 3, 2), (hb, 2, 1)] {
        let x = b.felt_const(FE::from(index));
        let bits = b.bit_dec(x, nbits);
        outs.push(b.cap_read(handle, &bits));
    }
    for o in outs {
        b.public(o);
    }
    super::compiler::compile(b.finish())
}

/// ★ Every lean table KIND's instruction columns are bound by the last
/// level's evaluation, on a program that has them all: the round, head and
/// byte tables, the select table, the cap and cap-read tables. One value of
/// any column changed in the verifier's copy refuses the honest proof, and
/// with the preprocessed check off (a mutation) it does not. The checked list
/// names every kind.
#[test]
fn every_lean_table_kinds_columns_are_bound_by_the_last_levels_evaluation() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::b3l_tables::{CAP_NAME, CAP_READ_NAME, HEAD_NAME, MUX_NAME, ROUND_NAME, TABLE_NAME};
    let program = every_kind();
    super::validator::validate(&program).expect("admissible");
    let build = build_last(&program, ALL_ON);
    let proof = prove_last(&program, &build);
    let a = &build.artifacts;
    verify_wlfm(a, &proof, &proof.public_words).expect("the honest proof verifies");
    let airs = a.airs();
    let refs = airs.air_refs();
    let lean_from = refs.len() - airs.b3l.refs().len();
    let mut kinds = std::collections::BTreeSet::new();
    let mut checked = 0usize;
    for (t, air) in refs.iter().enumerate().skip(lean_from) {
        for c in 0..a.counts[t] {
            let mut tampered = a.clone();
            let mut values = tampered.evaluated[t][c].evals().to_vec();
            values[0] += FE::one();
            tampered.evaluated[t][c] = multilinear::mle::Mle::new(values).expect("a column");
            let name = air.name();
            assert!(
                verify_wlfm(&tampered, &proof, &proof.public_words).is_err(),
                "{name} column {c}: a changed value is refused"
            );
            verify_wlfm_with(
                &tampered,
                &proof,
                &proof.public_words,
                VerifierChecks {
                    preprocessed: false,
                    ..VerifierChecks::ALL
                },
            )
            .unwrap_or_else(|e| panic!("{name} column {c}: with the check off: {e}"));
            kinds.insert(name.to_string());
            checked += 1;
        }
    }
    println!("LEAN KINDS BOUND: {checked} columns over {kinds:?}");
    for kind in [
        ROUND_NAME,
        HEAD_NAME,
        TABLE_NAME,
        MUX_NAME,
        CAP_NAME,
        CAP_READ_NAME,
    ] {
        assert!(
            kinds.contains(kind),
            "the checked list names {kind}: {kinds:?}"
        );
    }
}

/// The final polynomial is bound: one value of it changed is refused.
#[test]
fn a_changed_final_polynomial_value_is_refused() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use multilinear::whir_chain::RoundOpenings;
    let program = honest();
    let build = build_last(&program, ALL_ON);
    let proof = prove_last(&program, &build);
    let mut tampered = proof.clone();
    let mut hit = false;
    'find: for stack in tampered.proof.columns.iter_mut() {
        for chain in stack.polys.iter_mut() {
            for round in chain.rounds.iter_mut() {
                if let RoundOpenings::Extension(p) = &mut round.openings
                    && let Some(block) = p.next.first_mut()
                    && block.proof.merkle_path.is_empty()
                    && !block.values.is_empty()
                {
                    block.values[0] += math::field::element::FieldElement::<
                        crate::tables::types::GoldilocksExtension,
                    >::one();
                    hit = true;
                    break 'find;
                }
            }
        }
    }
    assert!(hit, "a chain of the fixture reaches its final polynomial");
    assert!(verify_wlfm(&build.artifacts, &tampered, &tampered.public_words).is_err());
}

/// A W-leg refuses a child under any lever of the last level: only the host
/// verifies the last level.
#[test]
fn a_w_leg_refuses_a_child_under_the_last_levels_levers() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let program = honest();
    for (name, last) in settings() {
        let build = build_last(&program, last);
        let child = super::wlfm_leg::WlfmChild {
            artifacts: build.artifacts.clone(),
            num_public_words: 4,
            cap_mux: None,
        };
        let e = super::wlfm_leg::wlfm_leg_program(&child)
            .expect_err("a child the in-guest verifier cannot check");
        println!("W-LEG REFUSES {name}: {e}");
    }
}
