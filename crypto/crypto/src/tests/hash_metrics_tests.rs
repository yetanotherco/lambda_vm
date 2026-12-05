//! ★ The verify-hash counters: the keccak backend is counted, and the hooks an
//! algebraic backend calls (`count_merkle_direct`, `count_merkle_node_direct`)
//! keep the subset invariant `merkle ⊆ total` on their own.
//!
//! ⚠ These run only under `--features hash-metrics`. That is the same reason the
//! module exists at all — the counters compile to nothing otherwise — but it
//! does mean a default `cargo test` does not execute them. `make lint`'s passes
//! do not enable the feature either; the gate is `cargo test -p crypto
//! --features hash-metrics`.

#![cfg(feature = "hash-metrics")]

use alloc::vec::Vec;
use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField as Fp;

use crate::hash_metrics::{Counts, count_merkle_direct, count_merkle_node_direct, reset, snapshot};
use crate::merkle_tree::backends::types::BatchKeccak256Backend;
use crate::merkle_tree::traits::IsMerkleTreeBackend;

type Keccak = BatchKeccak256Backend<Fp>;

/// The counters are process-global, so the cases take turns rather than
/// running concurrently. A mutex rather than `--test-threads=1`, so the
/// property does not depend on how the suite is invoked.
///
/// ⚠ Poisoning is IGNORED, and that is not laziness. A failing case panics
/// while holding this lock, and `unwrap()` would then panic every later case on
/// the poisoned mutex — turning one real failure into five, four of them
/// cascades. The counters are reset at the top of every measurement, so a
/// poisoned lock carries no stale state.
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serialise() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn leaf(n: usize) -> Vec<FieldElement<Fp>> {
    (0..n as u64)
        .map(|i| FieldElement::from(i * 7 + 1))
        .collect()
}

/// Hash one leaf and one parent under `B`, and report what the counters saw.
fn measure<B>() -> Counts
where
    B: IsMerkleTreeBackend<Node = [u8; 32], Data = Vec<FieldElement<Fp>>>,
{
    reset();
    let a = B::hash_data(&leaf(5));
    let b = B::hash_data(&leaf(6));
    let _ = B::hash_new_parent(&a, &b);
    snapshot()
}

/// The keccak backend is counted: two leaves and one parent.
#[test]
fn the_byte_backend_is_still_counted() {
    let _g = serialise();
    let c = measure::<Keccak>();

    assert_eq!(c.merkle, 3, "two leaves and one parent");
    assert_eq!(c.merkle_nodes, 1, "one parent");
    assert!(c.total >= c.merkle);
}

/// ⚠ **The subset invariant, on the path that could break it.** `merkle` must
/// never exceed `total`: the byte backends get `total` from the digest's own
/// `finalize`, and an algebraic backend has no digest to finalize, so its hooks
/// owe the bump themselves. A `count_merkle_direct` that forgot `TOTAL` would
/// land here.
#[test]
fn merkle_never_exceeds_total_on_the_algebraic_path() {
    let _g = serialise();
    reset();
    for _ in 0..16 {
        count_merkle_direct();
    }
    count_merkle_node_direct();
    let c = snapshot();
    assert_eq!(c.merkle, 17);
    assert_eq!(c.merkle_nodes, 1);
    assert!(
        c.total >= c.merkle,
        "total {} < merkle {} — the algebraic path did not bump total",
        c.total,
        c.merkle
    );
}

/// ✓ `reset` really resets, so one case cannot read another's counts.
#[test]
fn reset_clears_every_counter() {
    let _g = serialise();
    let _ = Keccak::hash_data(&leaf(4));
    reset();
    assert_eq!(snapshot(), Counts::default());
}
