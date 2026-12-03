use super::{led_order, multilinear_block, put_first};

/// The probe's groups go first in the order named, the rest keep phase B's
/// order; a group out of range or named twice is refused.
#[test]
fn named_groups_go_first_and_the_rest_keep_their_order() {
    assert_eq!(
        put_first(&[3, 1], vec![0, 1, 2, 3, 4]),
        Ok(vec![3, 1, 0, 2, 4])
    );
    assert_eq!(put_first(&[], vec![2, 0, 1]), Ok(vec![2, 0, 1]));
    assert_eq!(put_first(&[0, 2], vec![2, 1, 0]), Ok(vec![0, 2, 1]));
    assert!(put_first(&[5], vec![0, 1, 2]).is_err());
    assert!(put_first(&[1, 1], vec![0, 1, 2]).is_err());
}

const S: Option<usize> = Some(0);
const R: Option<usize> = Some(1);

/// The groups phase B rebuilds nothing of, then `lead` streamed groups,
/// then the interleave of what is left: the rest's first group comes after
/// `lead` + 1 streamed ones (the interleave's tie goes to the streamed
/// class).
#[test]
fn the_rests_first_group_follows_the_led_streamed_groups() {
    let classes = [None, S, S, S, S, S, S, R, R, None];
    let ones = [1u64; 10];
    assert_eq!(
        led_order(&classes, &ones, 2),
        vec![0, 9, 1, 2, 3, 7, 4, 5, 8, 6]
    );
    // A lead of 0, and a block with no rest group, are the interleave's.
    assert_eq!(
        led_order(&classes, &ones, 0),
        multilinear_block::interleaved_order(&classes, &ones)
    );
    let no_rest = [None, S, S, S];
    assert_eq!(
        led_order(&no_rest, &[1; 4], 3),
        multilinear_block::interleaved_order(&no_rest, &[1; 4])
    );
    // A lead past the class takes all of it, then the rest's.
    assert_eq!(
        led_order(&[R, S, None, S, R], &[1; 5], 9),
        vec![2, 1, 3, 0, 4]
    );
    // Nothing rebuilt: the group order.
    assert_eq!(led_order(&[None; 3], &[], 4), vec![0, 1, 2]);
}
