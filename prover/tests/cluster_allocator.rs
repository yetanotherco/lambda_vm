//! The `cluster` binary runs the CLI's process posture: jemalloc, never
//! purging, and on Linux transparent huge pages
//! (`lambda_vm_prover::alloc_purge::NEVER_PURGE_CONF`). Read back from the
//! running binary's own `CLUSTER ALLOCATOR` line, which it prints first; and
//! the CLI's block posture knobs, set when unset (`CLUSTER POSTURE SET`, second).
//!
//! Mutation: drop the binary's `#[global_allocator]` and the line reads
//! `serves=Some(false)` (jemalloc linked, the platform allocator serving);
//! drop its `_rjem_malloc_conf` export and the decay words read jemalloc's
//! defaults.
#![cfg(feature = "parallel")]

use std::process::Command;

#[test]
fn the_cluster_binary_runs_the_clis_allocator_posture() {
    // Run from a nextest archive on another machine, the compile-time path
    // names the build machine's target directory; nextest sets the binary's
    // path inside the extracted archive at run time.
    let binary = std::env::var_os("NEXTEST_BIN_EXE_cluster")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_cluster").into());
    let mut command = Command::new(binary);
    command
        .env_remove("_RJEM_MALLOC_CONF")
        .env_remove("MALLOC_CONF");
    for &(name, _) in lambda_vm_prover::lfm::whir_block_tree::POSTURE {
        command.env_remove(name);
    }
    let output = command.output().expect("the cluster binary runs");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let line = stderr
        .lines()
        .next()
        .expect("the binary prints its allocator line first");
    assert!(
        line.starts_with("CLUSTER ALLOCATOR: jemalloc serves=Some(true) ")
            && line.contains("dirty_decay_ms=Some(-1)")
            && line.contains("muzzy_decay_ms=Some(-1)"),
        "{stderr}"
    );
    if cfg!(target_os = "linux") {
        assert!(line.contains("thp=Some(\"always\")"), "{stderr}");
    }
    // The CLI's block posture, every knob set when the environment leaves
    // it unset.
    let posture = stderr
        .lines()
        .nth(1)
        .expect("the binary prints its posture line second");
    assert!(posture.starts_with("CLUSTER POSTURE SET: "), "{stderr}");
    for &(name, value) in lambda_vm_prover::lfm::whir_block_tree::POSTURE {
        let word = if name == lambda_vm_prover::lfm::whir_block_tree::POSTURE_TREE_CACHE_KNOB {
            format!("{name}=")
        } else {
            format!("{name}={value}")
        };
        assert!(posture.contains(&word), "{word}: {posture}");
    }
}
