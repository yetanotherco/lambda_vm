//! `LAMBDA_VM_TRACE=<list>`: the prover's optional reports, named in one
//! comma-separated word (for example `LAMBDA_VM_TRACE=memlog,walk`). Each
//! report is a measurement or a self-check: it prints lines and moves no proof
//! byte. Unset, none is on.
//!
//! | name | report |
//! |---|---|
//! | `argue-rounds` | the argue's host GKR rounds, timed |
//! | `coset` | each read-in-place first-round coset evaluation's shape and tile kernel |
//! | `card` | each card hold's wait, held time and wall-clock bounds |
//! | `head` | the head of a streamed phase A, stamped |
//! | `memlog` | the block's host memory at its build, commit and proof boundaries |
//! | `open` | each WHIR chain's opening stages, timed (synchronizes the card) |
//! | `placement` | the levels' streamed waves' CPU placement |
//! | `prefix-check` | the levels' prover checks each preprocessed prefix in a release build |
//! | `schedstat` | phase B's driver thread CPU time and run-queue delay |
//! | `split` | a level's prove split into its phases |
//! | `uploads` | a group's table uploads to the card, timed |
//! | `walk` | each window's walk timed by its parts |

use std::sync::OnceLock;

/// The process's environment word.
pub const TRACE_ENV: &str = "LAMBDA_VM_TRACE";

/// Whether `name` is in [`TRACE_ENV`]'s list. Read once per process.
pub fn on(name: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| parse(std::env::var(TRACE_ENV).ok().as_deref()))
        .iter()
        .any(|listed| listed == name)
}

fn parse(value: Option<&str>) -> Vec<String> {
    value
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn the_list_is_comma_separated_names() {
        assert!(parse(None).is_empty());
        assert!(parse(Some("")).is_empty());
        assert_eq!(parse(Some("memlog")), ["memlog"]);
        assert_eq!(parse(Some(" memlog , walk,,")), ["memlog", "walk"]);
    }
}
