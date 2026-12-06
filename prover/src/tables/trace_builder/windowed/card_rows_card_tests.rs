//! ★ The card-built rows' upload on the card (`math_cuda::card_rows`,
//! `LAMBDA_VM_CARD_ROWS`): a group's upload in the knob's
//! `order` (every copy, then every kernel) and in `words` (CPU logs kept on
//! the card) writes the words today's upload writes, group by group, in the
//! hand-out's order and again in the reverse order (phase B's re-uploads,
//! with the cache holding other chunks than the ones asked for). Each test
//! says that the mechanism moved (CPU tables served from the cache), so a
//! knob that did nothing cannot pass.
//!
//! Card only, and each test alone (`--test-threads=1`): the knob's override
//! and the cache are the process's.

use math::field::goldilocks::GoldilocksField as F;
use math_cuda::card_rows::{self, Mode};
use multilinear::gpu::{TableColumns, upload_tables};
use multilinear::records::Records;

use super::StreamTable;
use super::card_records_card_tests::{mismatches, records_chunks};
use crate::tables::MaxRowsConfig;
use crate::tests::windowed_builder_tests::run;

/// The tests here one at a time: each moves the card-rows mode override and
/// the logs' cache, both the process's, so two of them at once in a whole-lib
/// run read each other's mode and cache (one's "today's" pass ran under the
/// other's override, and declined, in a gate run where the two collided).
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Logs kept across groups (as inside a block's prove) while it lives; the
/// knob back and the cache empty however the test ends; the tests here one at
/// a time ([`ONE_AT_A_TIME`]).
struct Reset(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl Reset {
    fn new() -> Self {
        let one = ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        card_rows::begin();
        Self(one)
    }
}

impl Drop for Reset {
    fn drop(&mut self) {
        card_rows::FAULT_REGISTERS.store(0, std::sync::atomic::Ordering::Relaxed);
        card_rows::set_mode_override(None);
        card_rows::end();
    }
}

/// The groups' stores in `mode`, uploaded in `order` (indices into
/// `groups`), each `None` when the card declined it.
fn stores(
    groups: &[Vec<&Records>],
    order: &[usize],
    mode: Mode,
) -> Vec<(usize, Option<Vec<Vec<u64>>>)> {
    card_rows::set_mode_override(Some(mode));
    order
        .iter()
        .map(|&g| {
            let tables: Vec<TableColumns<'_, F>> =
                groups[g].iter().map(|r| TableColumns::Records(r)).collect();
            (g, upload_tables(&tables).and_then(|store| store.download()))
        })
        .collect()
}

/// Consecutive groups of `size` of the chunks, in hand-out order.
fn grouped(chunks: &[(StreamTable, usize, Records)], size: usize) -> Vec<Vec<&Records>> {
    chunks
        .chunks(size)
        .map(|g| g.iter().map(|(_, _, r)| r).collect())
        .collect()
}

/// Every group in `order` and `words`, forwards and backwards, against
/// today's: the words differing in each (0 everywhere). Returns the counters
/// of the words mode's two passes and today's stores, group by group. The
/// chunks are CPU's and SHIFT's records (the in-row format's).
fn compare(groups: &[Vec<&Records>], what: &str) -> (card_rows::Stats, Vec<Vec<Vec<u64>>>) {
    let forwards: Vec<usize> = (0..groups.len()).collect();
    let backwards: Vec<usize> = (0..groups.len()).rev().collect();
    card_rows::clear();
    let today = stores(groups, &forwards, Mode::Off);
    for (g, store) in &today {
        assert!(
            store.is_some(),
            "{what}: today's upload of group {g} declined"
        );
    }
    let want = |g: usize| today[g].1.as_ref().expect("today's store");
    let mut words_stats = card_rows::Stats::default();
    for (mode, order) in [
        (Mode::Order, &forwards),
        (Mode::Words, &forwards),
        (Mode::Words, &backwards),
    ] {
        if order == &forwards {
            card_rows::clear();
        }
        for (g, got) in stores(groups, order, mode) {
            let got = got.unwrap_or_else(|| panic!("{what}: {mode:?} declined group {g}"));
            let (count, first) = mismatches(&got, want(g));
            assert_eq!(
                count, 0,
                "{what}: {mode:?} group {g}: {count} words differ, the first at {first:?}"
            );
        }
        if mode == Mode::Words {
            let s = card_rows::stats();
            words_stats = s;
        }
    }
    let today = today
        .into_iter()
        .map(|(_, store)| store.expect("today's store"))
        .collect();
    (words_stats, today)
}

#[test]
fn card_rows_uploads_write_todays_words_forwards_and_backwards() {
    let _reset = Reset::new();
    let max_rows = MaxRowsConfig::small();
    let (mut hits, mut kept) = (0u64, 0u64);
    for name in [
        "all_loadstore_32",
        "all_instructions_64",
        "misalign_ld",
        "misalign_sd",
        "test_keccak256",
    ] {
        let (program, _) = run(name);
        for window in [7usize, 33] {
            let chunks = records_chunks(&program, &[], &max_rows, window, (0, None), true);
            for size in [3usize, 8] {
                let groups = grouped(&chunks, size);
                let (s, _) = compare(
                    &groups,
                    &format!("{name}, window {window}, groups of {size}"),
                );
                hits += s.cpu_hits;
                kept += s.cpu_kept;
                assert_eq!(s.declined, 0, "{name}: a group declined");
            }
        }
    }
    // Outside a block's prove nothing is kept past a group.
    card_rows::end();
    let (program, _) = run("test_keccak256");
    let chunks = records_chunks(&program, &[], &max_rows, 7, (0, None), true);
    let groups = grouped(&chunks, 8);
    let outside = stores(&groups, &[0], Mode::Words);
    assert!(outside[0].1.is_some(), "a group outside a block declined");
    assert_eq!(card_rows::held(), (0, 0), "logs kept outside a block");
    println!("CARD ROWS SMALL: CPU tables from the cache {hits} · kept {kept}");
    assert!(
        hits > 0 && kept > 0,
        "the mechanism did not move: hits {hits}, kept {kept}"
    );
}
