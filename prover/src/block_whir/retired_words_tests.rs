use super::{RETIRED_VALUES, RETIRED_WORDS, refuse_retired_words};
use crate::Error;

/// Each retired switch refuses the prove when set, whatever its value
/// (`0` and empty included), naming itself; unset, or another word set,
/// nothing.
#[test]
fn a_retired_switch_refuses_the_prove_naming_itself() {
    assert!(refuse_retired_words(|_| None).is_ok());
    assert!(
        refuse_retired_words(|n| (n == "LAMBDA_VM_BLOCK_WALKERS").then(|| "4".to_string())).is_ok()
    );
    // Every retired word is read nowhere else: the table is the whole list.
    assert_eq!(RETIRED_WORDS.len(), 85);
    for &(word, _) in RETIRED_WORDS {
        for value in ["0", "1", "", " 0 "] {
            let Err(Error::Prover(why)) =
                refuse_retired_words(|n| (n == word).then(|| value.to_string()))
            else {
                panic!("{word}={value} must refuse the prove");
            };
            assert!(
                why.starts_with(word) && why.contains("is no longer read"),
                "{why}"
            );
        }
    }
}

/// A live switch set to a value that is no longer a setting refuses the
/// prove naming the switch and the value; its other values do not.
#[test]
fn a_retired_value_refuses_the_prove_and_the_others_do_not() {
    for &(word, value, _) in RETIRED_VALUES {
        for set in [value.to_string(), format!(" {value} ")] {
            let Err(Error::Prover(why)) =
                refuse_retired_words(|n| (n == word).then(|| set.clone()))
            else {
                panic!("{word}={set} must refuse the prove");
            };
            assert!(why.starts_with(&format!("{word}={value}")), "{why}");
        }
    }
    for (word, value) in [
        ("LAMBDA_VM_ARGUE_ROUND_SLOT", "1"),
        ("LAMBDA_VM_ARGUE_ROUND_SLOT", "check"),
        ("LAMBDA_VM_ARGUE_INPUT_REAL", "check"),
        ("LAMBDA_VM_STREAM_CLASSES", "off"),
        ("LAMBDA_VM_STREAM_CLASSES", "priority"),
    ] {
        assert!(
            refuse_retired_words(|n| (n == word).then(|| value.to_string())).is_ok(),
            "{word}={value} must prove"
        );
    }
}
