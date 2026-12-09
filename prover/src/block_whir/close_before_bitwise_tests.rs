use super::{parse_close_before_bitwise, past_budget};

/// The knob is off unless it says `1`; other words refuse the prove.
#[test]
fn the_close_before_bitwise_knob_is_off_by_default_and_refuses_other_words() {
    for off in [None, Some(""), Some("0"), Some(" 0\n")] {
        assert!(!parse_close_before_bitwise(off).expect("off"), "{off:?}");
    }
    assert!(parse_close_before_bitwise(Some("1")).expect("on"));
    for bad in ["2", "on", "true", "yes"] {
        assert!(parse_close_before_bitwise(Some(bad)).is_err(), "{bad}");
    }
}

/// The close-ahead rule is the packer's own: a group past its budget with
/// the next shape added would close, one within it would not.
#[test]
fn the_close_ahead_rule_is_the_packers_budget() {
    let cap = multilinear::whir_chain::StackVars::new(10).expect("a stack");
    let small = (4usize, 10usize);
    let bitwise = (11usize, 20usize);
    assert!(!past_budget(&[small], small, cap, 8).expect("a layout"));
    assert!(past_budget(&[small], bitwise, cap, 8).expect("a layout"));
    assert!(past_budget(&[small, small], small, cap, 1).expect("a layout"));
}
