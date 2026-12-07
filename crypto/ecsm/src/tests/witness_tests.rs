//! Unit tests for ECSM/ECDAS witness generation (relocated from `witness.rs`).

use num_bigint::BigUint;

use crate::witness::compute_witness;
use crate::{n, to_le_32};

fn gx_le() -> [u8; 32] {
    let gx = BigUint::parse_bytes(
        b"79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798",
        16,
    )
    .expect("valid generator x hex");
    to_le_32(&gx)
}

#[test]
fn k_one_has_no_ecdas_steps() {
    let w = compute_witness(&to_le_32(&BigUint::from(1u8)), &gx_le()).expect("witness");
    assert!(w.steps.is_empty());
    assert_eq!(w.x_r, w.x_g); // 1·G = G
    assert_eq!(w.len_k, 0);
}

#[test]
fn witness_works_near_curve_order() {
    let gx = gx_le();
    let w = compute_witness(&to_le_32(&(n() - BigUint::from(1u8))), &gx).expect("witness");
    assert_eq!(w.x_r, gx); // (N-1)·G = -G shares x with G
    assert_eq!(w.len_k, 255);
}
