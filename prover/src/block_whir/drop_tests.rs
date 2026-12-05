use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{BLOCK_KEEP_BELOW, DROP_PURGE_BYTES, DropPurges, parse_keep_below, parse_keep_cells};
use crate::alloc_purge::Purge;

const G: u64 = 1 << 30;

/// `LAMBDA_VM_BLOCK_KEEP_CELLS_G`: unset, empty or `off` is no keep budget
/// (the default); a G-cell count above 0 is the budget in main cells; any
/// other word refuses.
#[test]
fn the_keep_budget_is_off_by_default_and_takes_g_cells_above_0() {
    for value in [None, Some(""), Some(" off ")] {
        assert_eq!(parse_keep_cells(value).ok(), Some(None), "{value:?}");
    }
    for (value, cells) in [
        ("20.9", 20_900_000_000u64),
        (" 21 ", 21_000_000_000),
        ("0.5", 500_000_000),
    ] {
        assert_eq!(
            parse_keep_cells(Some(value)).ok(),
            Some(Some(cells)),
            "{value}"
        );
    }
    for value in ["0", "-1", "on", "nan", "inf", "20.9G"] {
        assert!(parse_keep_cells(Some(value)).is_err(), "{value}");
    }
}

/// `LAMBDA_VM_BLOCK_KEEP_BACK_G`: unset or empty is the default margin,
/// 1.3 G cells below the arming point; `off` is none (the rollback); a
/// G-cell count above 0 is that margin in main cells; any other word
/// refuses.
#[test]
fn the_relative_keep_budget_defaults_to_1_3_g_cells_and_off_rolls_back() {
    assert_eq!(BLOCK_KEEP_BELOW, 1_300_000_000);
    for value in [None, Some(""), Some("  ")] {
        assert_eq!(
            parse_keep_below(value).ok(),
            Some(Some(BLOCK_KEEP_BELOW)),
            "{value:?}"
        );
    }
    assert_eq!(parse_keep_below(Some(" off ")).ok(), Some(None));
    for (value, cells) in [("1.3", 1_300_000_000u64), (" 2 ", 2_000_000_000)] {
        assert_eq!(
            parse_keep_below(Some(value)).ok(),
            Some(Some(cells)),
            "{value}"
        );
    }
    for value in ["0", "-1", "on", "nan", "1.3G"] {
        assert!(parse_keep_below(Some(value)).is_err(), "{value}");
    }
}

/// A jemalloc control of type `T` at `name`: written with `new` when
/// given, the old value returned.
fn mallctl<T: Copy + Default>(name: &std::ffi::CStr, new: Option<T>) -> Option<T> {
    let mut old = T::default();
    let mut old_len = std::mem::size_of::<T>();
    let mut new = new;
    let (new_ptr, new_len) = match new.as_mut() {
        Some(v) => (
            v as *mut T as *mut std::ffi::c_void,
            std::mem::size_of::<T>(),
        ),
        None => (std::ptr::null_mut(), 0),
    };
    // SAFETY: `name` is NUL-terminated; the old and new pointers point at a
    // `T` of the control's type, with their lengths.
    let rc = unsafe {
        tikv_jemalloc_sys::mallctl(
            name.as_ptr(),
            &mut old as *mut T as *mut std::ffi::c_void,
            &mut old_len,
            new_ptr,
            new_len,
        )
    };
    (rc == 0).then_some(old)
}

/// The allocator's resident bytes, the reading's other half, fall when a
/// purge hands back a freed gigabyte. The lib's test build runs jemalloc;
/// the calling thread's arena is set to keep its dirty pages until purged,
/// as the block's posture keeps them (`dirty_decay_ms:-1`), for the length
/// of the test.
#[test]
fn a_purge_hands_freed_pages_back_to_the_reading() {
    let resident = || {
        crate::alloc_purge::stats()
            .expect("jemalloc's stats")
            .resident as u64
    };
    let arena: u32 = mallctl(c"thread.arena", None).expect("the thread's arena");
    let decay =
        std::ffi::CString::new(format!("arena.{arena}.dirty_decay_ms")).expect("a control name");
    let was: isize = mallctl(&decay, Some(-1isize)).expect("the arena's decay");
    let mut blocks: Vec<Vec<u8>> = (0..256).map(|_| vec![0u8; 4 << 20]).collect();
    for block in &mut blocks {
        for page in block.chunks_mut(4096) {
            page[0] = 1;
        }
    }
    std::hint::black_box(&blocks);
    let held = resident();
    drop(blocks);
    let freed = resident();
    let purge = crate::alloc_purge::purge_now().expect("the test build purges");
    let purged = resident();
    mallctl(&decay, Some(was));
    assert!(
        freed + G / 2 > held,
        "the freed pages left at once: {held} → {freed} bytes"
    );
    assert!(
        purged + G / 2 < freed,
        "resident {freed} → {purged} bytes ({purge:?})"
    );
}

static PURGES: AtomicUsize = AtomicUsize::new(0);

fn counted() -> Option<Purge> {
    PURGES.fetch_add(1, Relaxed);
    Some(Purge {
        secs: 0.25,
        resident_before: (10 * G) as usize,
        resident_after: (6 * G) as usize,
    })
}

/// A purge starts once the dropped bytes reach the threshold, on a thread
/// of its own, and no second one within the spacing; its line counts it.
#[test]
fn partial_drops_purge_past_their_bytes_and_their_spacing() {
    let purges = DropPurges::new(counted);
    let start = PURGES.load(Relaxed);
    assert!(purges.dropped(DROP_PURGE_BYTES / 2).is_none());
    assert!(purges.dropped(DROP_PURGE_BYTES / 2 - 1).is_none());
    purges
        .dropped(1)
        .expect("the threshold starts a purge")
        .join()
        .expect("the purge");
    assert_eq!(PURGES.load(Relaxed) - start, 1);
    // Past the bytes again, but within the spacing: none.
    assert!(purges.dropped(DROP_PURGE_BYTES).is_none());
    assert_eq!(PURGES.load(Relaxed) - start, 1);
    assert_eq!(
        purges.line(),
        "BLOCK DROP: partial · 1 purges of the dropped tables' pages, 0.25 s, 4.00 GiB returned"
    );
}
