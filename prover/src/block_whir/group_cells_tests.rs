use super::group_cells;

/// Groups in AIR order weigh the same as before, and an index past the
/// shapes adds nothing (no panic).
#[test]
fn contiguous_groups_and_a_stray_index() {
    let shapes = [(4, 2), (1, 3), (2, 1)];
    assert_eq!(group_cells(&shapes, &[vec![0, 1], vec![2]]), vec![24, 4]);
    assert_eq!(group_cells(&shapes, &[vec![2, 9]]), vec![4]);
}
