use super::bitwise_from_tables_or_default;

/// The finish's BITWISE default: its LT, BRANCH and BYTEWISE lookups from
/// their tables, unless a deviation asks for phase 4's count from the ops.
#[test]
fn the_finish_takes_bitwise_from_its_tables_by_default() {
    assert!(bitwise_from_tables_or_default(None));
    assert!(bitwise_from_tables_or_default(Some(true)));
    assert!(!bitwise_from_tables_or_default(Some(false)));
}
