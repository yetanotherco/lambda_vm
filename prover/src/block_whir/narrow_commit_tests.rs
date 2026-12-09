use super::{NARROW_COMMIT_MARGIN_BYTES, narrow_commit_fits};

/// A narrow commit's store fits only with its words, its staging, a card
/// commit's price and the margin all within what is free; one byte short
/// refuses, and nothing overflows.
#[test]
fn a_narrow_commit_fits_with_its_store_staging_price_and_margin() {
    let (words, staging, price) = (2_480 << 20, 256 << 20, 6_000 << 20);
    let need = words + staging + price + NARROW_COMMIT_MARGIN_BYTES;
    assert!(narrow_commit_fits(words, staging, price, need));
    assert!(!narrow_commit_fits(words, staging, price, need - 1));
    assert!(!narrow_commit_fits(words, 0, price, words + price));
    assert!(!narrow_commit_fits(u64::MAX, staging, price, u64::MAX - 1));
}
