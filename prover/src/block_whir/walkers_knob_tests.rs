use super::{
    CardFill, Error, MAX_WALKERS, hardware_threads, parse_card_fill, parse_walkers,
    parse_walkers_on, records_admission, walkers_for_threads,
};

/// Streamed chunks are held as records only with live regeneration to drop
/// them, or kept on purpose: never with a store or with regeneration off
/// and parking, where none would ever leave the host. And never unless the
/// card was asked and the build is narrow and drops its streamed ops.
#[test]
fn records_need_live_regeneration_unless_kept() {
    for (asked, narrow_dropping, keep, live, admitted) in [
        (true, true, false, true, true),
        (true, true, true, true, true),
        (true, true, true, false, true),
        (true, true, false, false, false),
        (true, false, false, true, false),
        (true, false, true, true, false),
        (false, true, false, true, false),
        (false, true, true, true, false),
    ] {
        assert_eq!(
            records_admission(asked, narrow_dropping, keep, live).is_ok(),
            admitted,
            "asked {asked}, narrow and dropping {narrow_dropping}, keep {keep}, live {live}"
        );
    }
    assert!(
        records_admission(true, true, false, false)
            .is_err_and(|why| why.contains("live regeneration")),
        "the line says why"
    );
}

/// `LAMBDA_VM_BLOCK_WALKERS`: unset or empty is six walkers (the
/// default); 0 one walker (the rollback); 1 to 8 that many; any other
/// word refuses the prove.
#[test]
fn the_walkers_knob_defaults_to_6_takes_0_to_8_and_refuses_anything_else() {
    for (value, walkers) in [
        (None, 6),
        (Some(""), 6),
        (Some(" "), 6),
        (Some("0"), 0),
        (Some("1"), 1),
        (Some(" 3 "), 3),
        (Some("4"), 4),
        (Some("5"), 5),
        (Some("6"), 6),
        (Some(" 8 "), 8),
    ] {
        assert_eq!(parse_walkers(value).ok(), Some(walkers), "{value:?}");
    }
    for value in ["9", "16", "17", "-1", "Auto", "4x", "1.5"] {
        assert!(parse_walkers(Some(value)).is_err(), "{value}");
    }
}

/// `LAMBDA_VM_BLOCK_WALKERS=auto`: five walkers from 24 hardware threads
/// on, four below; unset takes six on any box, and a count overrides the
/// rule.
#[test]
fn the_walkers_rule_takes_5_from_24_threads_and_4_below() {
    for (threads, walkers) in [(1, 4), (8, 4), (16, 4), (23, 4), (24, 5), (32, 5), (256, 5)] {
        assert_eq!(
            parse_walkers_on(Some("auto"), threads).ok(),
            Some(walkers),
            "auto on {threads}"
        );
        assert_eq!(
            parse_walkers_on(Some(" auto "), threads).ok(),
            Some(walkers),
            "auto on {threads}, padded"
        );
        assert_eq!(
            parse_walkers_on(None, threads).ok(),
            Some(6),
            "unset on {threads}"
        );
        assert_eq!(parse_walkers_on(Some("4"), threads).ok(), Some(4));
    }
    assert!(walkers_for_threads(hardware_threads()) <= MAX_WALKERS);
}

/// `LAMBDA_VM_BLOCK_CARD_FILL`: `on` has the card fill every family, `off`
/// none; unset or empty is every family with the card's kernels and
/// nothing without; any other word refuses the prove.
#[test]
fn the_card_fill_knob_takes_off_and_on_and_refuses_anything_else() {
    let none = CardFill::default();
    let every = CardFill::EVERY;
    let card = cfg!(feature = "cuda");
    let default = if card { every } else { none };
    for (value, want) in [
        (None, default),
        (Some(""), default),
        (Some(" "), default),
        (Some("off"), none),
        (Some(" off "), none),
        (Some("on"), every),
        (Some(" on\n"), every),
    ] {
        assert_eq!(parse_card_fill(value).ok(), Some(want), "{value:?}");
    }
    // ★ Unset is every family (KECCAK_RND, CPU, MEMW_R and the row
    // families) with a card, nothing without.
    assert_eq!(CardFill::DEFAULT, default);
    assert_eq!(
        CardFill::DEFAULT.rows.any(),
        card,
        "the row families by default with the card's kernels"
    );
    assert_eq!(none.name(), "off");
    assert_eq!(
        every.name(),
        "keccak_rnd,cpu,memw_r,memw_a,load,store,memw,shift,mem_load,mem_store"
    );
    for value in [
        "1",
        "0",
        "ON",
        "Off",
        "yes",
        "true",
        "on,off",
        "keccak_rnd",
        "cpu,memw_r",
        "keccak_rnd,cpu,memw_r",
        "keccak_rnd,cpu,memw_r,memw_a,load,store,memw,shift",
        "MEMW_A",
    ] {
        let refused = parse_card_fill(Some(value));
        assert!(
            matches!(&refused, Err(Error::Prover(m)) if m.contains("LAMBDA_VM_BLOCK_CARD_FILL")),
            "{value}: {refused:?}"
        );
    }
}
