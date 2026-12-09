use super::{group_of_most_tables, parse_phase_b_many_first, put_first};

/// The knob is off unless it says `1`; other words refuse the prove.
#[test]
fn the_many_first_knob_is_off_by_default_and_refuses_other_words() {
    for off in [None, Some(""), Some("0"), Some(" 0\n")] {
        assert!(!parse_phase_b_many_first(off).expect("off"), "{off:?}");
    }
    assert!(parse_phase_b_many_first(Some("1")).expect("on"));
    for bad in ["2", "on", "true", "yes"] {
        assert!(parse_phase_b_many_first(Some(bad)).is_err(), "{bad}");
    }
}

/// The group of the most tables, the first by index on a tie; none of no
/// groups; and put first, the order stays a permutation.
#[test]
fn the_group_of_the_most_tables_goes_first() {
    let groups = vec![
        vec![0u32],
        vec![1, 2, 3],
        vec![4],
        vec![5, 6, 7],
        vec![8, 9],
    ];
    assert_eq!(group_of_most_tables(&groups), Some(1));
    assert_eq!(group_of_most_tables(&[]), None);
    let order = put_first(&[3], (0..5).collect()).expect("a permutation");
    assert_eq!(order, vec![3, 0, 1, 2, 4]);
}
