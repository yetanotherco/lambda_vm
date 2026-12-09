use crate::proof::options::{GoldilocksCubicProofOptions, ProofOptions, ProofOptionsError};

#[test]
fn default_grinding_is_20() {
    assert_eq!(
        GoldilocksCubicProofOptions::with_blowup(4)
            .unwrap()
            .grinding_factor,
        20
    );
    assert_eq!(
        GoldilocksCubicProofOptions::with_blowup(64)
            .unwrap()
            .grinding_factor,
        20
    );
}

#[test]
fn rejects_non_power_of_two() {
    assert!(matches!(
        GoldilocksCubicProofOptions::with_blowup(3),
        Err(ProofOptionsError::InvalidBlowup(3))
    ));
}

#[test]
fn rejects_blowup_one() {
    assert!(matches!(
        GoldilocksCubicProofOptions::with_blowup(1),
        Err(ProofOptionsError::InvalidBlowup(1))
    ));
}

#[test]
fn rejects_security_below_grinding() {
    assert!(matches!(
        GoldilocksCubicProofOptions::with_params(4, 10, 20),
        Err(ProofOptionsError::SecurityTooLow { .. })
    ));
}

#[test]
fn with_blowup_sets_default_final_poly_log_degree() {
    let opts = GoldilocksCubicProofOptions::with_blowup(2).expect("valid blowup");
    assert_eq!(opts.fri_final_poly_log_degree, 7);
}

#[test]
fn default_test_options_sets_final_poly_log_degree() {
    assert_eq!(
        ProofOptions::default_test_options().fri_final_poly_log_degree,
        7
    );
}
