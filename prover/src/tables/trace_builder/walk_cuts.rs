//! `LAMBDA_VM_WALK_CUTS` selects equivalent window-walk implementations. Unset, empty or `all`
//! enables all parts. `none` disables them and a list selects named parts.
//!
//! - `prescan` rejects halting cycles as the collector reads the log.
//! - `const` counts instruction-only lookups per DECODE row, weighted by execution count.
//! - `one-loop` counts CPU ops and routes them in one pass.
//! - `slots` counts in-row register checks where they are emitted.
//! - `rows-sized` sizes word-table lists from the previous window on the walker.
//! - `count-direct` counts word and shift lookups without temporary lists.

use crate::Error;

/// The parts of `LAMBDA_VM_WALK_CUTS` that are on. The knob defaults to
/// [`WalkCuts::all`]. The type's `Default` is [`WalkCuts::none`], which
/// `WindowedTraceBuilder::new` uses when constructed without the knob.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkCuts {
    /// The halt check folded into the collect, no pass of its own.
    pub prescan: bool,
    /// A CPU row's three instruction lookups counted by DECODE row.
    pub constant: bool,
    /// The count's pass over the CPU ops folded into the routing's.
    pub one_loop: bool,
    /// The register slots' lookups counted where made.
    pub slots: bool,
    /// Size the word tables' lists from the last window.
    pub rows_sized: bool,
    /// Count word and shift lookups without heap lists.
    pub count_direct: bool,
}

impl WalkCuts {
    /// The knob's words.
    pub(crate) const WORDS: &'static str =
        "prescan, const, one-loop, slots, rows-sized, count-direct";

    /// No part on: the walk as before the knob.
    pub fn none() -> Self {
        Self::default()
    }

    /// All six parts, as selected by the knob's `all` and default.
    pub fn all() -> Self {
        Self {
            prescan: true,
            constant: true,
            one_loop: true,
            slots: true,
            rows_sized: true,
            count_direct: true,
        }
    }

    /// Unset, blank or `all` selects all six parts. `none` selects no part.
    /// In a comma-separated list, `all` enables all six and each other word
    /// enables its own part.
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, Error> {
        let mut cuts = Self::none();
        let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
            return Ok(Self::all());
        };
        if value == "none" {
            return Ok(cuts);
        }
        for word in value.split(',').map(str::trim) {
            match word {
                "all" => cuts = Self::all(),
                "prescan" => cuts.prescan = true,
                "const" => cuts.constant = true,
                "one-loop" => cuts.one_loop = true,
                "slots" => cuts.slots = true,
                "rows-sized" => cuts.rows_sized = true,
                "count-direct" => cuts.count_direct = true,
                _ => {
                    return Err(Error::Prover(format!(
                        "LAMBDA_VM_WALK_CUTS={value}: a comma-separated list of {}, all, or \
                         none (unset: {default})",
                        Self::WORDS,
                        default = Self::all().describe(),
                    )));
                }
            }
        }
        Ok(cuts)
    }

    /// The knob from the environment.
    pub(crate) fn from_env() -> Result<Self, Error> {
        Self::parse(std::env::var("LAMBDA_VM_WALK_CUTS").ok().as_deref())
    }

    /// The enabled parts as a comma-separated list, or `none`.
    pub fn describe(self) -> String {
        let parts: Vec<&str> = [
            (self.prescan, "prescan"),
            (self.constant, "const"),
            (self.one_loop, "one-loop"),
            (self.slots, "slots"),
            (self.rows_sized, "rows-sized"),
            (self.count_direct, "count-direct"),
        ]
        .into_iter()
        .filter_map(|(on, word)| on.then_some(word))
        .collect();
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(",")
        }
    }
}

/// Each part alone, then the environment default: the arms a test compares with none.
#[cfg(test)]
pub(crate) fn each_part_and_all() -> Vec<(&'static str, WalkCuts)> {
    WalkCuts::WORDS
        .split(", ")
        .map(|word| (word, WalkCuts::parse(Some(word)).expect("its own word")))
        .chain([("all", WalkCuts::parse(None).unwrap())])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::WalkCuts;

    #[test]
    fn the_walk_cuts_knob_defaults_to_all_six_parts() {
        for value in [None, Some(""), Some("  "), Some("all")] {
            let cuts = WalkCuts::parse(value).unwrap();
            assert_eq!(
                cuts.describe(),
                "prescan,const,one-loop,slots,rows-sized,count-direct"
            );
            assert!(cuts.rows_sized && cuts.count_direct);
        }
    }

    #[test]
    fn the_walk_cuts_knob_keeps_the_four_part_opt_out() {
        let cuts = WalkCuts::parse(Some("prescan,const, one-loop ,slots")).unwrap();
        assert_eq!(cuts.describe(), "prescan,const,one-loop,slots");
        assert!(!cuts.rows_sized && !cuts.count_direct);
        for value in ["none", " none "] {
            assert_eq!(WalkCuts::parse(Some(value)).ok(), Some(WalkCuts::none()));
        }
        assert_eq!(WalkCuts::none(), WalkCuts::default());
        assert_eq!(WalkCuts::none().describe(), "none");
    }

    /// Each part's word enables it alone. Unknown words refuse the prove.
    #[test]
    fn the_walk_cuts_knob_takes_its_words_and_refuses_the_rest() {
        let one = |word: &str| WalkCuts::parse(Some(word)).expect(word);
        let none = WalkCuts::default();
        assert_eq!(
            one(" prescan "),
            WalkCuts {
                prescan: true,
                ..none
            }
        );
        assert_eq!(
            one("const"),
            WalkCuts {
                constant: true,
                ..none
            }
        );
        assert_eq!(
            one("one-loop"),
            WalkCuts {
                one_loop: true,
                ..none
            }
        );
        assert_eq!(
            one("slots"),
            WalkCuts {
                slots: true,
                ..none
            }
        );
        assert_eq!(
            one("rows-sized"),
            WalkCuts {
                rows_sized: true,
                ..none
            }
        );
        assert_eq!(
            one("count-direct"),
            WalkCuts {
                count_direct: true,
                ..none
            }
        );
        assert_eq!(one("rows-sized,count-direct,all"), WalkCuts::all());
        assert_eq!(one("all,rows-sized,count-direct"), WalkCuts::all());
        assert_eq!(
            one(WalkCuts::WORDS).describe(),
            WalkCuts::WORDS.replace(' ', "")
        );
        for bad in [
            "pre-scan",
            "prescan,",
            "none,prescan",
            "prescan,none",
            "0",
            "1",
            "PRESCAN",
            "one_loop",
            "constant",
        ] {
            assert!(WalkCuts::parse(Some(bad)).is_err(), "{bad}");
        }
    }
}
