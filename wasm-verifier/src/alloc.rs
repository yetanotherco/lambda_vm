//! The threads build's global allocator: sixteen dlmalloc heaps, each behind
//! its own lock, instead of std's one heap behind one spin lock.
//!
//! With std's allocator every allocation of every worker takes the same spin
//! lock; on the verifier that made four threads 2.5x slower than one and
//! eight threads 7x slower. Here an allocation takes the first free heap,
//! starting from one picked by the caller's stack address (each thread has
//! its own stack, so a thread mostly returns to the same heap). A free goes
//! to the heap that owns the pointer's 64 KiB page: each heap grows the
//! memory itself and records the pages it got.

use core::alloc::{GlobalAlloc, Layout};
use core::arch::wasm32;
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use dlmalloc::{Allocator, Dlmalloc};

const HEAPS: usize = 16;
const PAGE: usize = 64 * 1024;
/// Pages of a 4 GiB memory.
const PAGES: usize = 1 << 16;
const NO_OWNER: u8 = u8::MAX;

/// The heap that grew each page.
static OWNER: [AtomicU8; PAGES] = [const { AtomicU8::new(NO_OWNER) }; PAGES];

/// One heap's pages: `memory.grow`, recorded in [`OWNER`].
struct Pages(u8);

unsafe impl Allocator for Pages {
    fn alloc(&self, size: usize) -> (*mut u8, usize, u32) {
        let pages = size.div_ceil(PAGE);
        let prev = wasm32::memory_grow(0, pages);
        if prev == usize::MAX {
            return (ptr::null_mut(), 0, 0);
        }
        for page in prev..prev + pages {
            OWNER[page].store(self.0, Ordering::Release);
        }
        let base = (prev * PAGE) as *mut u8;
        let size = pages * PAGE;
        // The last page of the address space: a pointer may not wrap to 0
        // (as dlmalloc's own wasm system allocator does).
        if (prev * PAGE).wrapping_add(size) == 0 {
            return (base, size - 16, 0);
        }
        (base, size, 0)
    }

    fn remap(&self, _ptr: *mut u8, _old: usize, _new: usize, _can_move: bool) -> *mut u8 {
        ptr::null_mut()
    }

    fn free_part(&self, _ptr: *mut u8, _old: usize, _new: usize) -> bool {
        false
    }

    fn free(&self, _ptr: *mut u8, _size: usize) -> bool {
        false
    }

    fn can_release_part(&self, _flags: u32) -> bool {
        false
    }

    fn allocates_zeros(&self) -> bool {
        true
    }

    fn page_size(&self) -> usize {
        PAGE
    }
}

struct Heap {
    locked: AtomicBool,
    heap: UnsafeCell<Dlmalloc<Pages>>,
}

// SAFETY: `heap` is only touched while `locked` is held.
unsafe impl Sync for Heap {}

impl Heap {
    const fn new(index: u8) -> Self {
        Self {
            locked: AtomicBool::new(false),
            heap: UnsafeCell::new(Dlmalloc::new_with_allocator(Pages(index))),
        }
    }

    fn try_lock(&self) -> Option<Guard<'_>> {
        // Lazily: a guard built for a failed attempt would unlock the holder's
        // lock when dropped.
        self.locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
            .then(|| Guard(self))
    }

    fn lock(&self) -> Guard<'_> {
        loop {
            if let Some(guard) = self.try_lock() {
                return guard;
            }
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
    }
}

struct Guard<'a>(&'a Heap);

impl Guard<'_> {
    #[allow(clippy::mut_from_ref)]
    fn heap(&self) -> &mut Dlmalloc<Pages> {
        // SAFETY: the guard holds the heap's lock.
        unsafe { &mut *self.0.heap.get() }
    }
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.locked.store(false, Ordering::Release);
    }
}

const fn heaps() -> [Heap; HEAPS] {
    let mut out = [const { Heap::new(0) }; HEAPS];
    let mut i = 0;
    while i < HEAPS {
        out[i] = Heap::new(i as u8);
        i += 1;
    }
    out
}

static HEAP: [Heap; HEAPS] = heaps();

/// A starting heap for this thread: its stack address, in 1 MiB steps.
#[inline]
fn home() -> usize {
    let marker = 0u8;
    let sp = ptr::addr_of!(marker) as usize;
    ((sp >> 20).wrapping_mul(0x9E37_79B9) >> 7) % HEAPS
}

fn owner(ptr: *mut u8) -> &'static Heap {
    let owner = OWNER[ptr as usize / PAGE].load(Ordering::Acquire);
    assert!(owner != NO_OWNER, "freed a pointer no heap owns");
    &HEAP[owner as usize]
}

pub struct ShardedDlmalloc;

unsafe impl GlobalAlloc for ShardedDlmalloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let start = home();
        loop {
            for k in 0..HEAPS {
                if let Some(guard) = HEAP[(start + k) % HEAPS].try_lock() {
                    // SAFETY: GlobalAlloc's contract.
                    return unsafe { guard.heap().malloc(layout.size(), layout.align()) };
                }
            }
            core::hint::spin_loop();
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let start = home();
        loop {
            for k in 0..HEAPS {
                if let Some(guard) = HEAP[(start + k) % HEAPS].try_lock() {
                    // SAFETY: GlobalAlloc's contract.
                    return unsafe { guard.heap().calloc(layout.size(), layout.align()) };
                }
            }
            core::hint::spin_loop();
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let guard = owner(ptr).lock();
        // SAFETY: `ptr` came from this heap with `layout`.
        unsafe { guard.heap().free(ptr, layout.size(), layout.align()) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let guard = owner(ptr).lock();
        // SAFETY: `ptr` came from this heap with `layout`; a moved block
        // stays in the same heap.
        unsafe {
            guard
                .heap()
                .realloc(ptr, layout.size(), layout.align(), new_size)
        }
    }
}
