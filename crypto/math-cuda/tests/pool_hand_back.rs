//! The page-locked pool between two blocks of a resident prover: what one block
//! frees serves the next, whichever arenas either uses. No card: a stand-in
//! locks the pool. One test of it, in a process of its own, so that nothing else
//! takes from the pool.
#![cfg(target_os = "linux")]

use std::ffi::c_void;

use math_cuda::pinned::{self, PoolClass};
use tikv_jemalloc_sys as jem;

const MIB: usize = 1 << 20;

/// What the global allocator would ask of jemalloc, in a scope of the pool.
fn take(class: PoolClass, bytes: usize, flags: i32) -> usize {
    let _scope = pinned::scope_in(class, bytes);
    // SAFETY: a plain allocation, freed by `give`.
    let ptr = unsafe { jem::mallocx(bytes, flags) };
    assert!(!ptr.is_null());
    ptr as usize
}

fn give(at: usize, bytes: usize) {
    // SAFETY: `at` came from `take(_, bytes, _)`.
    unsafe { jem::sdallocx(at as *mut c_void, bytes, 0) };
}

/// The purge a resident prover runs between two blocks.
fn purge() {
    // SAFETY: a control that takes no value.
    let rc = unsafe {
        jem::mallctl(
            c"arena.4096.purge".as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(rc, 0, "purge");
}

fn fill(at: usize, bytes: usize, tag: u8) {
    // SAFETY: `bytes` bytes of a live allocation.
    unsafe { std::ptr::write_bytes(at as *mut u8, tag, bytes) };
}

fn holds(at: usize, bytes: usize, tag: u8) -> bool {
    // SAFETY: as in `fill`, and written there.
    let all = unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
    all.iter().all(|&b| b == tag)
}

fn in_pool(got: &[usize], bytes: usize) -> usize {
    got.iter()
        .filter(|&&at| pinned::is_pinned(at as *const u8, bytes))
        .count()
}

/// The pool's hooks rest on how jemalloc 5.3.0 asks for a step and joins free
/// extents (`hook_alloc` and `Ranges::take` in the pool). Neither is in its
/// documentation, and only its debug assertions see a broken rule of the second:
/// read both again before raising this version.
#[test]
fn the_hooks_were_written_for_this_jemalloc() {
    let mut version: *const std::ffi::c_char = std::ptr::null();
    let mut len = std::mem::size_of_val(&version);
    // SAFETY: `version` gives back a pointer to a static NUL-terminated string.
    let version = unsafe {
        let rc = jem::mallctl(
            c"version".as_ptr(),
            (&raw mut version).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!(rc, 0, "version");
        std::ffi::CStr::from_ptr(version).to_string_lossy()
    };
    assert!(version.starts_with("5.3.0-1-"), "{version}");
}

#[test]
fn a_block_finds_the_pool_whole_after_a_long_one() {
    pinned::set_lock(|_, _| true);
    assert_eq!(pinned::set_pool_gib_for_tests(2), 2);
    let locked = pinned::lock_pool().expect("the pool");
    assert_eq!(locked.locked, 2 << 30);

    // A long block: one arena takes the whole pool, and pageable memory past it.
    let bytes = 24 * MIB;
    let long: Vec<usize> = (0..128)
        .map(|_| take(PoolClass::ExecLogs, bytes, 0))
        .collect();
    let first = in_pool(&long, bytes);
    assert!((80..128).contains(&first), "{first} from the pool");
    long.iter().for_each(|&at| fill(at, bytes, 0xab));
    long.iter().for_each(|&at| give(at, bytes));
    let before = pinned::stats();
    purge();
    let after = pinned::stats();
    println!(
        "pool with the arenas: {} MiB before the purge, {} after",
        before.carved_bytes >> 20,
        after.carved_bytes >> 20
    );
    assert!(
        after.carved_bytes < 64 * MIB as u64,
        "the arenas' own books stay"
    );

    // The next block, in other arenas: all of it from the pool, and zeros where
    // it asks for zeros.
    let next: Vec<usize> = (0..first - 2)
        .map(|_| take(PoolClass::Shared, bytes, jem::MALLOCX_ZERO))
        .collect();
    assert_eq!(in_pool(&next, bytes), next.len());
    assert!(next.iter().all(|&at| holds(at, bytes, 0)));
    next.iter().for_each(|&at| give(at, bytes));
    purge();

    // An arena gives back the front of an extent and keeps the rest: the front
    // never goes whole to another arena, or jemalloc could join the two arenas'
    // free extents (`Ranges::take` in the pool). A thread stays bound to the
    // first arena: when the last one leaves, jemalloc purges it.
    let (whole, half) = (40 * MIB, 16 * MIB);
    let (bound, is_bound) = std::sync::mpsc::channel();
    let (leave, stay) = std::sync::mpsc::channel::<()>();
    let stays = std::thread::spawn(move || {
        let _scope = pinned::scope_in(PoolClass::ExecLogs, whole);
        bound.send(()).expect("the test waits");
        let _ = stay.recv();
    });
    is_bound.recv().expect("bound");
    let first = take(PoolClass::ExecLogs, whole, 0);
    let carved = pinned::stats().carved_bytes;
    give(first, whole);
    let front = take(PoolClass::ExecLogs, half, 0);
    let rest = take(PoolClass::ExecLogs, half, 0);
    assert_eq!(rest / MIB - front / MIB, 16, "one after the other");
    assert_eq!(pinned::stats().carved_bytes, carved, "one extent, split");
    give(front, half);
    purge();
    let other = take(PoolClass::Shared, half, 0);
    assert_ne!(other / 4096, front / 4096, "the front, whole");
    fill(rest, half, 1);
    fill(other, half, 2);
    give(other, half);
    give(rest, half);
    let (a, b) = (
        take(PoolClass::ExecLogs, whole, 0),
        take(PoolClass::Shared, whole, 0),
    );
    fill(a, whole, 3);
    fill(b, whole, 4);
    assert!(holds(a, whole, 3) && holds(b, whole, 4));
    give(a, whole);
    give(b, whole);
    drop(leave);
    stays.join().expect("the bound thread");
    purge();

    // Purges inside a block, with other arenas' buffers live between the
    // ranges given back: no buffer is ever another's.
    std::thread::scope(|s| {
        for t in 0..8usize {
            s.spawn(move || {
                let mut live: Vec<(usize, usize, u8)> = Vec::new();
                let mut seed = t as u64 + 1;
                for k in 0..400usize {
                    // xorshift: sizes, and which buffer goes.
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let bytes = MIB + (seed as usize >> 8) % (12 * MIB);
                    let tag = (t * 31 + k) as u8;
                    let at = take(PoolClass::Shared, bytes, 0);
                    fill(at, bytes, tag);
                    live.push((at, bytes, tag));
                    if live.len() > 24 {
                        let (at, bytes, tag) = live.swap_remove(seed as usize % live.len());
                        assert!(holds(at, bytes, tag), "thread {t}, round {k}");
                        give(at, bytes);
                    }
                    if k % 16 == t {
                        purge();
                    }
                }
                for (at, bytes, tag) in live {
                    assert!(holds(at, bytes, tag), "thread {t}, at its end");
                    give(at, bytes);
                }
            });
        }
    });
    purge();
    let end = pinned::stats();
    assert!(
        end.carved_bytes < 64 * MIB as u64,
        "{} bytes not given back",
        end.carved_bytes
    );
}
