use crate::Error;

#[test]
fn a_stale_card_rows_word_refuses_the_prove_and_names_the_values() {
    let refusal = |word| multilinear::gpu::card_rows_refusal_of(word).map_err(Error::Prover);
    for word in [
        "derive",
        " derive ",
        "1",
        "registers",
        "equal",
        "yes",
        "Words",
    ] {
        let Err(Error::Prover(why)) = refusal(Some(word)) else {
            panic!("LAMBDA_VM_CARD_ROWS={word} must refuse the prove");
        };
        assert!(why.contains("LAMBDA_VM_CARD_ROWS"), "{why}");
        assert!(why.contains("off, order or words"), "{why}");
    }
    for word in [
        None,
        Some(""),
        Some("off"),
        Some("0"),
        Some("order"),
        Some(" words "),
    ] {
        assert!(refusal(word).is_ok(), "{word:?} must prove");
    }
}
