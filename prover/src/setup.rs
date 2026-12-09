//! The block prover's production posture, as library defaults.
//!
//! [`POSTURE`] holds the knobs the block's measurements run under. Each is
//! already the library's default when unset, so nothing writes the process
//! environment. The CLI's block commands and the cluster runner call
//! [`install`] before their first proof, for the line that says what the
//! posture set; a knob the environment sets wins.

use std::sync::OnceLock;

/// The production posture the block's measurements run under: the knobs the
/// suite env sets that change behaviour or performance, at its values (ULTRA's
/// and BIG's W3 env). The base hash is not posture: it is the build's
/// (`hash_pin::BLOCK_BASE`, the only base `block_whir::checked_base` admits).
/// The measurement-only `LAMBDA_VM_BASE_SPLIT` is not posture, and the
/// allocator's never-purge posture is compiled into the binary. Neither is
/// `LAMBDA_VM_MAX_ROWS_LOG2`: the block cuts every chunked table at 2^21 rows
/// (`BlockOptions::production`), a height its verifier bounds, and the word is
/// read only by the epoch pipeline and the monolithic prove.
pub const POSTURE: &[(&str, &str)] = &[
    ("LFM_WHIR_RETENTION", "1"),
    ("LFM_EXEC_PARALLEL", "1"),
    ("LAMBDA_VM_GRIND_SCAN_FACTOR", "8"),
    ("LAMBDA_VM_GRIND_GRID", "1024"),
];

/// What the posture does in an environment: the knobs it sets (each posture
/// knob the environment leaves unset) and the ones the environment already
/// sets.
#[derive(Clone, Debug)]
pub struct PosturePlan {
    pub set: Vec<(&'static str, &'static str)>,
    pub env: Vec<String>,
}

/// The posture against the environment `env`.
pub fn posture_plan(env: impl Fn(&str) -> Option<String>) -> PosturePlan {
    let mut plan = PosturePlan {
        set: Vec::new(),
        env: Vec::new(),
    };
    for &(name, value) in POSTURE {
        match env(name) {
            Some(v) => plan.env.push(format!("{name}={v}")),
            None => plan.set.push((name, value)),
        }
    }
    plan
}

/// The posture's plan, once per process. Every knob in it has its posture
/// value as the library default (`the_posture_knobs_are_library_defaults`).
pub fn install() -> &'static PosturePlan {
    static PLAN: OnceLock<PosturePlan> = OnceLock::new();
    PLAN.get_or_init(|| posture_plan(|name| std::env::var(name).ok()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The posture sets exactly the knobs the environment leaves unset.
    #[test]
    fn the_posture_sets_only_unset_knobs() {
        let all = posture_plan(|_| None);
        assert_eq!(all.set, POSTURE.to_vec());
        assert!(all.env.is_empty());
        let mine = posture_plan(|n| (n == "LFM_EXEC_PARALLEL").then(|| "0".to_string()));
        assert!(mine.set.iter().all(|(n, _)| *n != "LFM_EXEC_PARALLEL"));
        assert_eq!(mine.env, vec!["LFM_EXEC_PARALLEL=0".to_string()]);
    }

    /// Each posture knob takes its posture value when unset (read from the
    /// source, so the test does not depend on the process's environment).
    #[test]
    fn the_posture_knobs_are_library_defaults() {
        let whir = include_str!("../../crypto/math-cuda/src/whir.rs");
        assert!(whir.contains("math::env_word::switch_or(\"LFM_WHIR_RETENTION\", true)"));
        let executor = include_str!("lfm/executor.rs");
        assert!(executor.contains("math::env_word::switch_or(\"LFM_EXEC_PARALLEL\", true)"));
        let grinding = include_str!("../../crypto/math-cuda/src/grinding.rs");
        for (name, value) in POSTURE {
            match *name {
                "LAMBDA_VM_GRIND_SCAN_FACTOR" => assert!(
                    grinding.contains(&format!("pub const SCAN_FACTOR_DEFAULT: u32 = {value};"))
                ),
                "LAMBDA_VM_GRIND_GRID" => {
                    assert!(grinding.contains(&format!("pub const GRID_DEFAULT: u32 = {value};")))
                }
                "LFM_WHIR_RETENTION" | "LFM_EXEC_PARALLEL" => assert_eq!(*value, "1"),
                other => panic!("{other}: a posture knob with no library default"),
            }
        }
    }
}
