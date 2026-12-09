use super::RestOrder;

fn order() -> RestOrder {
    RestOrder::new(vec![21, 6, 38, 38, 17], false)
}

/// A table out of order, of another AIR's width, past the AIRs, or a
/// stream that stops short: refused, as an error.
#[test]
fn a_table_out_of_order_wrong_or_missing_is_refused() {
    let mut o = order();
    o.admit(0, Some(21)).expect("0");
    let err = o.admit(2, Some(38)).expect_err("1 is due");
    assert!(
        format!("{err:?}").contains("came where table 1 was due"),
        "{err:?}"
    );
    let mut o = order();
    let err = o.admit(0, Some(6)).expect_err("BITWISE is 21 wide");
    assert!(
        format!("{err:?}").contains("6 columns, its AIR declares 21"),
        "{err:?}"
    );
    let mut o = order();
    for (position, width) in [(0, Some(21)), (1, Some(6)), (2, None)] {
        o.admit(position, width).expect("in order");
    }
    let err = o.finish().expect_err("two AIRs never came");
    assert!(
        format!("{err:?}").contains("table 3 of the rest was never laid out"),
        "{err:?}"
    );
    let mut o = RestOrder::new(vec![21], false);
    o.admit(0, Some(21)).expect("0");
    let err = o.admit(1, Some(6)).expect_err("past the AIRs");
    assert!(
        format!("{err:?}").contains("past the run's 1 tables"),
        "{err:?}"
    );
}

/// With BITWISE handed on last, the rest is due in AIR order but its first
/// table (BITWISE), which comes after every other: that order is taken, AIR
/// order is refused at BITWISE's turn, and without the flag BITWISE late is
/// refused.
#[test]
fn with_bitwise_last_the_rest_is_due_in_air_order_but_bitwise() {
    let mut o = RestOrder::new(vec![21, 6, 38, 38, 17], true);
    for (position, width) in [
        (1, Some(6)),
        (2, None),
        (3, Some(38)),
        (4, Some(17)),
        (0, Some(21)),
    ] {
        o.admit(position, width).expect("BITWISE last");
    }
    o.finish().expect("every AIR reached");
    let mut o = RestOrder::new(vec![21, 6, 38, 38, 17], true);
    let err = o.admit(0, Some(21)).expect_err("BITWISE is due last");
    assert!(
        format!("{err:?}").contains("came where table 1 was due"),
        "{err:?}"
    );
    let mut o = order();
    let err = o.admit(1, Some(6)).expect_err("BITWISE is due first");
    assert!(
        format!("{err:?}").contains("came where table 0 was due"),
        "{err:?}"
    );
}
