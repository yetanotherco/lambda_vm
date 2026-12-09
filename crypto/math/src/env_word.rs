//! One reading for the prover's switch and number words in the environment.
//!
//! A switch is `0`, `1`, `off` or `on`; a number is a plain decimal (digits,
//! with at most one `.`). Spaces around a word are ignored, and an empty word
//! reads as unset (`FOO= cmd` is the shell's way of clearing a variable).
//! Anything else refuses the run with the word's name and value: a typo that
//! fell back to a default would run a configuration nobody asked for.
//!
//! Words that name one of several forms (a format, a mode, a list) keep their
//! own parsers; this module is for the on/off and count words.

/// A switch's spelling: `Some(false)` for `0`/`off`, `Some(true)` for
/// `1`/`on`, `None` unset or empty; any other word is refused.
pub fn switch_word(name: &str, word: Option<&str>) -> Result<Option<bool>, String> {
    match word.map(str::trim) {
        None | Some("") => Ok(None),
        Some(w) if w == "0" || w.eq_ignore_ascii_case("off") => Ok(Some(false)),
        Some(w) if w == "1" || w.eq_ignore_ascii_case("on") => Ok(Some(true)),
        Some(w) => Err(format!(
            "{name}={w:?} is refused: a switch takes 0, 1, off or on"
        )),
    }
}

/// A number's spelling: `None` unset or empty, else the decimal it spells
/// (digits with at most one `.`, read as `T`); any other word is refused.
pub fn number_word<T: core::str::FromStr>(
    name: &str,
    word: Option<&str>,
) -> Result<Option<T>, String> {
    let w = match word.map(str::trim) {
        None | Some("") => return Ok(None),
        Some(w) => w,
    };
    let digits = w.bytes().filter(u8::is_ascii_digit).count();
    let dots = w.bytes().filter(|&b| b == b'.').count();
    let refused = || format!("{name}={w:?} is refused: it takes a number");
    if digits == 0 || digits + dots != w.len() || dots > 1 {
        return Err(refused());
    }
    w.parse().map(Some).map_err(|_| refused())
}

/// The environment's word for `name`; a word that is not unicode is refused.
pub fn read(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(word) => Some(word),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(word)) => {
            refuse(format!("{name}={word:?} is refused: not unicode"))
        }
    }
}

/// [`switch_word`] of the environment's word for `name`. Refuses the run on
/// a word it does not take.
pub fn switch(name: &str) -> Option<bool> {
    switch_word(name, read(name).as_deref()).unwrap_or_else(|why| refuse(why))
}

/// [`switch`], `default` when unset.
pub fn switch_or(name: &str, default: bool) -> bool {
    switch(name).unwrap_or(default)
}

/// [`number_word`] of the environment's word for `name`. Refuses the run on
/// a word it does not take.
pub fn number<T: core::str::FromStr>(name: &str) -> Option<T> {
    number_word(name, read(name).as_deref()).unwrap_or_else(|why| refuse(why))
}

/// A configuration the run does not take: the reason on stderr, then a
/// panic carrying it.
fn refuse(why: String) -> ! {
    eprintln!("{why}");
    panic!("{why}")
}

#[cfg(test)]
mod tests {
    use super::{number_word, switch_word};

    #[test]
    fn a_switch_takes_0_1_off_and_on_only() {
        let s = |w: Option<&str>| switch_word("W", w);
        assert_eq!(s(None), Ok(None));
        assert_eq!(s(Some("")), Ok(None));
        assert_eq!(s(Some("  ")), Ok(None));
        for off in ["0", " 0 ", "off", "OFF"] {
            assert_eq!(s(Some(off)), Ok(Some(false)), "{off:?}");
        }
        for on in ["1", "1 ", "on", "On"] {
            assert_eq!(s(Some(on)), Ok(Some(true)), "{on:?}");
        }
        for bad in ["2", "true", "false", "yes", "01", "o n"] {
            let err = s(Some(bad)).unwrap_err();
            assert!(
                err.starts_with("W=") && err.contains("0, 1, off or on"),
                "{err}"
            );
        }
    }

    #[test]
    fn a_number_takes_a_plain_decimal_only() {
        assert_eq!(number_word::<u64>("N", None), Ok(None));
        assert_eq!(number_word::<u64>("N", Some(" ")), Ok(None));
        assert_eq!(number_word::<u64>("N", Some(" 42 ")), Ok(Some(42)));
        assert_eq!(number_word::<f64>("N", Some("2.5")), Ok(Some(2.5)));
        for bad in [
            "-1", "1e3", "inf", "NaN", "0x10", "1.2.3", ".", "on", "4 GiB",
        ] {
            let err = number_word::<f64>("N", Some(bad)).unwrap_err();
            assert!(err.contains("takes a number"), "{bad:?}: {err}");
        }
        assert!(number_word::<u8>("N", Some("300")).is_err(), "out of range");
        assert!(
            number_word::<u64>("N", Some("2.5")).is_err(),
            "not an integer"
        );
    }
}
