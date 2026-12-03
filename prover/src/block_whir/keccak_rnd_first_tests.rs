use super::{RestOrder, keccak_rnd_first_or_default, keccak_rnd_positions};

fn counts(copy: usize, keccak: usize, keccak_rnd: usize) -> crate::TableCounts {
    crate::TableCounts {
        cpu: 1,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 0,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak,
        keccak_rnd,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy,
        blake3: 1,
        is_wh: 1,
        ecrec: 0,
    }
}

/// The rest's AIR names for `counts`, as far as KECCAK_RND's tables and
/// one table past them: the five fixed tables, COPY, KECCAK, KECCAK_RND.
fn names(copy: usize, keccak: usize, keccak_rnd: usize) -> Vec<String> {
    ["BITWISE", "DECODE", "KECCAK_RC", "REGISTER", "HALT"]
        .iter()
        .map(|n| n.to_string())
        .chain((0..copy).map(|i| format!("COPY[{i}]")))
        .chain((0..keccak).map(|i| format!("KECCAK[{i}]")))
        .chain((0..keccak_rnd).map(|i| format!("KECCAK_RND[{i}]")))
        .chain(["ECSM[0]".to_string()])
        .collect()
}

/// KECCAK_RND's positions follow the five fixed tables, COPY's and
/// KECCAK's; a name in that range that is not KECCAK_RND's, or a range
/// past the AIRs, is refused.
#[test]
fn keccak_rnd_positions_are_its_range_and_name_its_airs() {
    let owned = names(4, 1, 3);
    let n: Vec<&str> = owned.iter().map(String::as_str).collect();
    assert_eq!(
        keccak_rnd_positions(&counts(4, 1, 3), &n).ok(),
        Some(vec![10, 11, 12])
    );
    assert_eq!(
        keccak_rnd_positions(&counts(4, 1, 0), &n).ok(),
        Some(Vec::new()),
        "no KECCAK_RND table"
    );
    // One COPY table fewer in the counts: the range starts at a KECCAK.
    let err = keccak_rnd_positions(&counts(3, 1, 3), &n).expect_err("off by one");
    assert!(format!("{err:?}").contains("table 9"), "{err:?}");
    let mut wrong = n.clone();
    wrong[11] = "ECSM[0]";
    let err = keccak_rnd_positions(&counts(4, 1, 3), &wrong).expect_err("a stray name");
    assert!(format!("{err:?}").contains("table 11"), "{err:?}");
    let err = keccak_rnd_positions(&counts(4, 1, 3), &n[..12]).expect_err("past the AIRs");
    assert!(format!("{err:?}").contains("table 12"), "{err:?}");
}

/// With KECCAK_RND's positions first and BITWISE last, the rest is due in
/// that order: it is taken, AIR order is refused at the first KECCAK_RND
/// table's turn, and without `first` a KECCAK_RND table early is refused.
#[test]
fn with_keccak_rnd_first_the_rest_is_due_with_keccak_rnd_first() {
    let widths = vec![21, 6, 38, 38, 17, 9];
    let mut o = RestOrder::with_first(widths.clone(), &[3, 4], true);
    for (position, width) in [
        (3, Some(38)),
        (4, None),
        (1, Some(6)),
        (2, Some(38)),
        (5, Some(9)),
        (0, Some(21)),
    ] {
        o.admit(position, width).expect("KECCAK_RND first");
    }
    o.finish().expect("every AIR reached");
    let mut o = RestOrder::with_first(widths.clone(), &[3, 4], true);
    let err = o.admit(1, Some(6)).expect_err("3 is due");
    assert!(
        format!("{err:?}").contains("came where table 3 was due"),
        "{err:?}"
    );
    let mut o = RestOrder::with_first(widths, &[], true);
    let err = o.admit(3, Some(38)).expect_err("1 is due");
    assert!(
        format!("{err:?}").contains("came where table 1 was due"),
        "{err:?}"
    );
}

/// KECCAK_RND first unless a deviation asks for AIR order.
#[test]
fn keccak_rnd_first_is_the_default_unless_a_deviation_says_otherwise() {
    assert!(keccak_rnd_first_or_default(None));
    assert!(keccak_rnd_first_or_default(Some(true)));
    assert!(!keccak_rnd_first_or_default(Some(false)));
}
