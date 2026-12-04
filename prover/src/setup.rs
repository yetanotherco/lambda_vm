//! The block prover's production posture, as library defaults.
//!
//! [`POSTURE`] holds the knobs the block's measurements run under. Four of
//! them are already the library's defaults when unset; the other two
//! (`TABLE_PARALLELISM`, `LFM_PRECOMPUTED_TREE_CACHE_CAP`) are installed by
//! [`install`] into the STARK prover, so nothing writes the process
//! environment. The CLI's block commands and the cluster runner call
//! [`install`] before their first proof; a knob the environment sets wins.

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
/// `LFM_PRECOMPUTED_TREE_CACHE_CAP`'s posture follows the host target
/// ([`posture_tree_cache_cap`]): the table's 64 from a 64 GiB target up, 16
/// below it.
pub const POSTURE: &[(&str, &str)] = &[
    ("TABLE_PARALLELISM", "4"),
    ("LFM_WHIR_RETENTION", "1"),
    ("LFM_PRECOMPUTED_TREE_CACHE_CAP", "64"),
    ("LFM_EXEC_PARALLEL", "1"),
    ("LAMBDA_VM_GRIND_SCAN_FACTOR", "8"),
    ("LAMBDA_VM_GRIND_GRID", "1024"),
];

/// The precomputed-tree cache's knob, whose posture follows the host target.
pub const POSTURE_TREE_CACHE_KNOB: &str = "LFM_PRECOMPUTED_TREE_CACHE_CAP";

/// The host target (GiB, [`crate::block_whir::memory_target_bytes`]) from
/// which the posture keeps [`POSTURE`]'s 64 precomputed-tree cache entries.
pub const POSTURE_TREE_CACHE_FULL_TARGET_GIB: u64 = 64;

/// `LFM_PRECOMPUTED_TREE_CACHE_CAP`'s posture for a host `target` in bytes:
/// 64 entries (≈ 100 MiB each, ≈ 6.2 GiB once full) from a
/// [`POSTURE_TREE_CACHE_FULL_TARGET_GIB`] target up, 16 below it, where the
/// ≈ 4.7 GiB they free count for more than the hits they lose. A miss only
/// rebuilds the tree: the cache's key is the root, so nothing a proof commits
/// to moves (#1013's rule, 49c4bb512).
pub fn posture_tree_cache_cap(target: u64) -> &'static str {
    if target >= POSTURE_TREE_CACHE_FULL_TARGET_GIB << 30 {
        "64"
    } else {
        "16"
    }
}

/// What the posture does in an environment: the knobs it sets (each posture
/// knob the environment leaves unset), the ones the environment already sets,
/// and notes on the knobs it set to something other than the table's value.
#[derive(Clone, Debug)]
pub struct PosturePlan {
    pub set: Vec<(&'static str, &'static str)>,
    pub env: Vec<String>,
    pub notes: Vec<String>,
}

/// The posture against the environment `env` and the host `target` (bytes):
/// the precomputed-tree cache's cap follows the target
/// ([`posture_tree_cache_cap`]).
pub fn posture_plan(env: impl Fn(&str) -> Option<String>, target: impl Fn() -> u64) -> PosturePlan {
    let mut plan = PosturePlan {
        set: Vec::new(),
        env: Vec::new(),
        notes: Vec::new(),
    };
    for &(name, value) in POSTURE {
        if let Some(v) = env(name) {
            plan.env.push(format!("{name}={v}"));
            continue;
        }
        if name == POSTURE_TREE_CACHE_KNOB {
            let target = target();
            let cap = posture_tree_cache_cap(target);
            if cap != value {
                plan.notes.push(format!(
                    "BLOCK POSTURE: {name}={cap}, not {value}: the host target is {:.1} GiB \
                     (LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB, else the cgroup or MemTotal less 10 GiB)",
                    target as f64 / (1u64 << 30) as f64
                ));
            }
            plan.set.push((name, cap));
            continue;
        }
        plan.set.push((name, value));
    }
    plan
}

/// Install the posture as the library's defaults, once per process, and
/// return its plan: `TABLE_PARALLELISM` and the precomputed-tree cache's cap
/// go to the STARK prover; the other four knobs' library defaults are already
/// their posture values (`the_other_posture_knobs_are_library_defaults`).
/// A knob the environment sets is left to the environment.
pub fn install() -> &'static PosturePlan {
    static PLAN: OnceLock<PosturePlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let plan = posture_plan(
            |name| std::env::var(name).ok(),
            crate::block_whir::memory_target_bytes,
        );
        for &(name, value) in &plan.set {
            let n: usize = value.parse().expect("a posture value is a count");
            match name {
                "TABLE_PARALLELISM" => stark::prover::set_table_parallelism_default(n),
                POSTURE_TREE_CACHE_KNOB => stark::prover::set_precomputed_tree_cache_cap_default(n),
                _ => {}
            }
        }
        plan
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The posture sets exactly the knobs the environment leaves unset.
    #[test]
    fn the_posture_sets_only_unset_knobs() {
        let roomy = || 110u64 << 30;
        let all = posture_plan(|_| None, roomy);
        assert_eq!(all.set, POSTURE.to_vec());
        assert!(all.env.is_empty() && all.notes.is_empty());
        let mine = posture_plan(
            |n| (n == "TABLE_PARALLELISM").then(|| "8".to_string()),
            roomy,
        );
        assert!(mine.set.iter().all(|(n, _)| *n != "TABLE_PARALLELISM"));
        assert_eq!(mine.env, vec!["TABLE_PARALLELISM=8".to_string()]);
    }

    /// The precomputed-tree cache's posture follows the host target: 64
    /// entries from a 64 GiB target up, 16 below it (with a note), and a value
    /// the environment sets is left alone.
    #[test]
    fn the_tree_cache_posture_follows_the_host_target() {
        const CAP: &str = POSTURE_TREE_CACHE_KNOB;
        let none = |_: &str| None;
        let cap = |plan: &PosturePlan| plan.set.iter().find(|(n, _)| *n == CAP).map(|(_, v)| *v);
        let big = posture_plan(none, || 64u64 << 30);
        assert_eq!(cap(&big), Some("64"));
        assert!(big.notes.is_empty());
        let small = posture_plan(none, || 38u64 << 30);
        assert_eq!(cap(&small), Some("16"));
        assert_eq!(small.notes.len(), 1, "the note says why");
        let set = posture_plan(|n| (n == CAP).then(|| "32".to_string()), || 38u64 << 30);
        assert_eq!(cap(&set), None, "the environment's value stays");
        assert_eq!(set.env, vec![format!("{CAP}=32")]);
    }

    /// [`install`] sets the two knobs it owns and leaves the other four to
    /// the library: each of those reads its posture value when unset (read
    /// from the source, so the test does not depend on the process's
    /// environment).
    #[test]
    fn the_other_posture_knobs_are_library_defaults() {
        let install_src = include_str!("setup.rs");
        assert!(
            install_src.contains(
                "\"TABLE_PARALLELISM\" => stark::prover::set_table_parallelism_default(n)"
            )
        );
        assert!(install_src.contains(
            "POSTURE_TREE_CACHE_KNOB => stark::prover::set_precomputed_tree_cache_cap_default(n)"
        ));
        let whir = include_str!("../../crypto/math-cuda/src/whir.rs");
        assert!(whir.contains("std::env::var(\"LFM_WHIR_RETENTION\")\n            .map(|v| v != \"0\")\n            .unwrap_or(true)"));
        let executor = include_str!("lfm/executor.rs");
        assert!(executor.contains("None | Some(\"\") | Some(\"1\") => Schedule::LevelParallel"));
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
                "TABLE_PARALLELISM" | POSTURE_TREE_CACHE_KNOB => {}
                other => panic!("{other}: a posture knob with no library default"),
            }
        }
    }
}
