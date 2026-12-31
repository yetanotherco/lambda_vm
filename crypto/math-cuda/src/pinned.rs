//! Host memory the card reads at DMA speed: a pool of page-locked memory,
//! locked once before any prove, and jemalloc arenas that hand it out for the
//! buffers a group's upload reads.
//!
//! A copy from pageable memory crosses the driver's own staging buffer on the
//! calling thread, and on a block's commit it takes longer than the commit
//! beside it. From page-locked memory the same copy is a DMA the call only
//! queues. Locking memory is serialized across the process and holds every
//! other thread's driver calls while it runs, so it is done once, up front
//! ([`lock_pool`]), and never while a prove runs: the arenas hand out the pool
//! and, once it is spent, plain pageable memory, which is slower and never
//! wrong.
//!
//! With a nonzero `LAMBDA_VM_PINNED_POOL_GIB` (read once; unset sizes the pool
//! from available host memory) and the
//! pool locked, a producer allocates a buffer the card will read inside
//! [`scope`]: the thread is bound to one of [`ARENAS`] arenas of ours for that
//! allocation alone, and the buffer is an ordinary allocation of the global
//! allocator, freed the same way. Under another global allocator the binding
//! moves nothing. Only allocations of at least [`MIN_BYTES`] bind, above the
//! thread cache, so no small block of ours is handed to code outside a scope.
//!
//! The arenas' hooks carve each extent from the pool, or take it from
//! jemalloc's default hooks once the pool is spent. They never decommit or
//! unmap an extent, and never merge two extents that lie in different pieces
//! of the pool (each piece is locked apart). At a purge, and when the last
//! thread bound to it leaves, an arena gives its free extents back to the
//! hooks, and any arena's next extent can come from them: the pool's as they
//! are, the others with their pages returned to the system (where it takes
//! them) and only once the pool is spent. So a block's allocations find the
//! pool whole again after a purge, whichever arenas the block before it filled.
//! The hooks allocate nothing, and the locks they take are held for a search of
//! a list and no driver call, so jemalloc is never re-entered.
//!
//! A copy from or into page-locked memory returns before the DMA ends, where
//! one through pageable memory returns after it. The buffers made here are
//! read on the card only by a group's upload, which synchronizes its stream
//! before it returns. Their pages must never be handed back to the OS
//! (`madvise`) while locked: a caller that would checks [`is_pinned`] first.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use cudarc::driver::sys;
use tikv_jemalloc_sys as jem;

/// The arenas the producers share, a thread to each in turn.
pub const ARENAS: usize = 8;

/// The smallest allocation that binds: above any thread cache.
pub const MIN_BYTES: usize = 1 << 20;

/// The least the hooks ask of the default ones at once: what the extent they
/// need leaves of it serves the next ones.
pub const OVERFLOW_STEP: usize = 64 << 20;

/// The pool is locked a piece at a time; an extent never spans two pieces.
pub const PIECE: usize = 1 << 30;

/// The extents the hooks keep track of; past this many, an extent the
/// default hooks made is not recorded (and can merge with nothing).
const MAX_CHUNKS: usize = 1 << 14;

/// The pool's size, `LAMBDA_VM_PINNED_POOL_GIB` GiB; 0 is off. Unset, it is
/// sized from the smaller of physical RAM and the process's cgroup limit.
pub fn pool_gib() -> usize {
    *POOL_GIB.get_or_init(|| {
        math::env_word::number("LAMBDA_VM_PINNED_POOL_GIB").unwrap_or_else(|| {
            default_pool_gib(host_memory_bytes().map(|bytes| (bytes >> 30) as usize))
        })
    })
}

/// The pool used to calibrate the one-card prover's memory policy.
pub const DEFAULT_POOL_GIB: usize = 30;

/// Use the measured pool at 112 GiB and up. Below 112 GiB keep three
/// quarters of RAM available for pageable prover allocations and the OS.
pub fn default_pool_gib(memory_gib: Option<usize>) -> usize {
    match memory_gib {
        Some(gib) if gib >= 112 => DEFAULT_POOL_GIB,
        Some(gib) => gib / 4,
        None => 0,
    }
}

/// The smaller of physical RAM and the process's cgroup limit.
pub fn host_memory_bytes() -> Option<u64> {
    let physical = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            let kib = info
                .lines()
                .find_map(|line| line.strip_prefix("MemTotal:"))?;
            kib.split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
                .map(|kib| kib << 10)
        });
    physical.into_iter().chain(cgroup_limit()).min()
}

fn cgroup_limit() -> Option<u64> {
    let cgroups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroups
        .lines()
        .filter_map(|line| {
            let (_, controllers, path) = {
                let mut parts = line.splitn(3, ':');
                (parts.next()?, parts.next()?, parts.next()?)
            };
            let (root, file) = if controllers.is_empty() {
                ("/sys/fs/cgroup", "memory.max")
            } else if controllers.split(',').any(|name| name == "memory") {
                ("/sys/fs/cgroup/memory", "memory.limit_in_bytes")
            } else {
                return None;
            };
            let root = std::path::Path::new(root);
            root.join(path.trim_start_matches('/'))
                .ancestors()
                .take_while(|dir| dir.starts_with(root))
                .filter_map(|dir| std::fs::read_to_string(dir.join(file)).ok())
                .filter_map(|value| value.trim().parse::<u64>().ok())
                .filter(|&bytes| bytes < (1 << 60)) // cgroup v1's unlimited sentinel
                .min()
        })
        .min()
}

static POOL_GIB: OnceLock<usize> = OnceLock::new();

#[cfg(target_os = "linux")]
static POOL_PREFAULT: OnceLock<bool> = OnceLock::new();
#[cfg(target_os = "linux")]
fn pool_prefault() -> bool {
    *POOL_PREFAULT.get_or_init(|| math::env_word::switch_or("LAMBDA_VM_PINNED_POOL_PREFAULT", true))
}

/// Whether the pool is asked for.
pub fn enabled() -> bool {
    pool_gib() > 0
}

/// Whether the pool is locked and hands out its memory: a scope binds only
/// then ([`scope`]).
pub fn ready() -> bool {
    POOL_READY.load(Ordering::Acquire)
}

/// Sets the pool's size in a test process that has not read the knob yet;
/// the size it has.
#[doc(hidden)]
pub fn set_pool_gib_for_tests(gib: usize) -> usize {
    let _ = POOL_GIB.set(gib);
    pool_gib()
}

/// Whether an allocation of `bytes` binds, with the pool `ready`.
fn binds(bytes: usize, ready: bool) -> bool {
    ready && bytes >= MIN_BYTES
}

/// A thread bound to one of the arenas until it drops; the thread's own arena
/// again after. Inert when the allocation is small, the pool is not locked or
/// the arenas could not be made.
#[must_use]
pub struct Scope(Option<u32>);

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            set_thread_arena(previous);
        }
    }
}

/// Which of the pool's arenas a scope binds to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolClass {
    /// One of [`ARENAS`] shared arenas, a thread to each in turn.
    Shared,
    /// The executor's window buffers' own arena, whatever thread asks: a
    /// window's buffer freed after one run is the next run's, where a new
    /// thread bound to another shared arena would carve more of the pool.
    ExecLogs,
}

/// Binds this thread to one of the shared arenas for an allocation of
/// `bytes` ([`PoolClass::Shared`]).
pub fn scope(bytes: usize) -> Scope {
    scope_in(PoolClass::Shared, bytes)
}

/// Binds this thread to `class`'s arena for an allocation of `bytes`.
pub fn scope_in(class: PoolClass, bytes: usize) -> Scope {
    if !binds(bytes, POOL_READY.load(Ordering::Acquire)) {
        return Scope(None);
    }
    let Some(arenas) = arenas() else {
        return Scope(None);
    };
    if bytes <= arenas.tcache_max {
        return Scope(None);
    }
    let mine = match class {
        PoolClass::Shared => arenas.ids[thread_slot() % ARENAS],
        PoolClass::ExecLogs => arenas.logs,
    };
    match thread_arena() {
        Some(previous) if set_thread_arena(mine) => {
            let now = PENDING.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
            PENDING_MOST.fetch_max(now, Ordering::Relaxed);
            REQUESTED.fetch_add(bytes as u64, Ordering::Relaxed);
            USABLE.fetch_add(usable(bytes), Ordering::Relaxed);
            Scope(Some(previous))
        }
        _ => Scope(None),
    }
}

/// Where an upload's host bytes come from, for the tally by source
/// ([`upload_sources`]): what each upload site sends, or the thread's
/// [`with_source`] around a records table's copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum UploadSource {
    /// Anything no site names.
    Other = 0,
    /// A wide table's columns, eight bytes a cell.
    Wide,
    /// A narrow table's packed bytes.
    Narrow,
    /// The CPU table's logs (the executor's window buffers).
    CpuLogs,
    /// The CPU table's side records (the in-row register format).
    CpuSides,
    /// KECCAK_RND's and the lean BLAKE3 round's operations.
    RoundOps,
    /// The memory and shift families' rows and operations.
    MemoryRows,
    /// An LFM chip table's prefix and values.
    LfmChip,
    /// A derived table's cycle list.
    CycleLists,
}

impl UploadSource {
    /// Every source, in tally order.
    pub const ALL: [UploadSource; 9] = [
        Self::Other,
        Self::Wide,
        Self::Narrow,
        Self::CpuLogs,
        Self::CpuSides,
        Self::RoundOps,
        Self::MemoryRows,
        Self::LfmChip,
        Self::CycleLists,
    ];

    /// Its name in the report.
    pub fn name(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::Wide => "wide",
            Self::Narrow => "narrow",
            Self::CpuLogs => "cpu logs",
            Self::CpuSides => "cpu sides",
            Self::RoundOps => "round ops",
            Self::MemoryRows => "memory rows",
            Self::LfmChip => "lfm chips",
            Self::CycleLists => "cycle lists",
        }
    }
}

std::thread_local! {
    /// The source this thread's untagged uploads count under ([`with_source`]).
    static SOURCE: Cell<u8> = const { Cell::new(0) };
}

/// `f` with this thread's untagged uploads ([`note_upload`]) counted under
/// `source`; the thread's source before it again after.
pub fn with_source<R>(source: UploadSource, f: impl FnOnce() -> R) -> R {
    let before = SOURCE.with(|s| s.replace(source as u8));
    struct Back(u8);
    impl Drop for Back {
        fn drop(&mut self) {
            SOURCE.with(|s| s.set(self.0));
        }
    }
    let _back = Back(before);
    f()
}

const SOURCES: usize = UploadSource::ALL.len();
static SOURCE_BYTES: [AtomicU64; SOURCES] = [const { AtomicU64::new(0) }; SOURCES];
static SOURCE_PINNED: [AtomicU64; SOURCES] = [const { AtomicU64::new(0) }; SOURCES];

/// The bytes [`note_upload`] saw by source so far in this process, and how
/// many of them came from the pool: `(source, bytes, from the pool)`.
pub fn upload_sources() -> Vec<(UploadSource, u64, u64)> {
    UploadSource::ALL
        .iter()
        .map(|&s| {
            (
                s,
                SOURCE_BYTES[s as usize].load(Ordering::Relaxed),
                SOURCE_PINNED[s as usize].load(Ordering::Relaxed),
            )
        })
        .collect()
}

/// `bytes` from `ptr` going to the card: counted, and counted as page-locked
/// when they lie in the pool, under the thread's source ([`with_source`]).
pub fn note_upload(ptr: *const u8, bytes: usize) {
    let source = SOURCE.with(Cell::get) as usize;
    note_upload_from(UploadSource::ALL[source.min(SOURCES - 1)], ptr, bytes);
}

/// [`note_upload`] under `source`.
pub fn note_upload_from(source: UploadSource, ptr: *const u8, bytes: usize) {
    UPLOAD_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    SOURCE_BYTES[source as usize].fetch_add(bytes as u64, Ordering::Relaxed);
    if POOL_READY.load(Ordering::Acquire) && is_pinned(ptr, bytes) {
        UPLOAD_PINNED.fetch_add(bytes as u64, Ordering::Relaxed);
        SOURCE_PINNED[source as usize].fetch_add(bytes as u64, Ordering::Relaxed);
        let _ = PENDING.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |p| {
            Some(p.saturating_sub(bytes as u64))
        });
    }
}

/// Whether `bytes` from `ptr` lie in one locked piece of the pool.
pub fn is_pinned(ptr: *const u8, bytes: usize) -> bool {
    let at = ptr as usize;
    chunk_of(at).is_some_and(|k| {
        let chunk = &CHUNKS[k];
        chunk.pinned.load(Ordering::Acquire)
            && at + bytes <= chunk.base.load(Ordering::Relaxed) + chunk.len.load(Ordering::Relaxed)
    })
}

/// Whether the driver has `ptr` as page-locked host memory: its own answer,
/// for a test on a card.
#[doc(hidden)]
pub fn driver_has_locked(ptr: *const u8) -> bool {
    let mut flags = 0u32;
    // SAFETY: the driver only reads `ptr` as an address.
    unsafe {
        sys::cuMemHostGetFlags(&mut flags, ptr.cast_mut().cast()) == sys::CUresult::CUDA_SUCCESS
    }
}

/// What locking the pool took ([`lock_pool`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolLocked {
    /// Bytes asked for, and bytes of the pieces the driver locked.
    pub bytes: u64,
    pub locked: u64,
    pub pieces: usize,
    /// Pieces the driver refused (left pageable).
    pub refused: usize,
    /// Wall seconds for the whole operation.
    pub seconds: f64,
    /// Seconds mapping and advising, touching, reading smaps, and registering.
    pub map_seconds: f64,
    pub touch_seconds: f64,
    pub smaps_seconds: f64,
    pub register_seconds: f64,
    /// First-touch workers (zero when the driver faults the pool in).
    pub touch_threads: usize,
    /// Anonymous huge-page bytes after first touch, when read from smaps.
    pub huge_page_bytes: Option<u64>,
}

/// Locks the pool, once: `LAMBDA_VM_PINNED_POOL_GIB` GiB of fresh memory,
/// locked a [`PIECE`] at a time. On Linux the pool is advised onto huge pages
/// and faulted in from several threads before the driver locks it, which
/// roughly halves the lock's time (a 32 GiB pool: 3.2 s to 1.8 s, of which the
/// driver's part 0.23 s); `LAMBDA_VM_PINNED_POOL_PREFAULT=0` leaves the
/// faulting to the driver, as before.
/// `None` when the pool is off, the card is not up, or the pool was locked
/// already. Call it before any prove: while the driver locks the pool, every
/// other thread's driver calls wait.
pub fn lock_pool() -> Option<PoolLocked> {
    let gib = pool_gib();
    if gib == 0 || POOL_TRIED.swap(true, Ordering::AcqRel) {
        return None;
    }
    if LOCK.load(Ordering::Acquire) == 0 {
        let backend = crate::device::main_backend().ok()?;
        let context = backend.ctx.cu_ctx();
        // SAFETY: the context is the backend's, alive for the process.
        if unsafe { sys::cuCtxSetCurrent(context) } != sys::CUresult::CUDA_SUCCESS {
            return None;
        }
        CONTEXT.store(context, Ordering::Release);
    }
    let t = Instant::now();
    let bytes = gib.checked_mul(PIECE)?;
    let (base, mut report) = lock_mapping(
        bytes,
        PIECE,
        #[cfg(target_os = "linux")]
        pool_prefault().then_some(advise_huge_pages),
        |piece, len, locked| {
            let k = NCHUNKS.fetch_add(1, Ordering::AcqRel);
            if k < MAX_CHUNKS {
                let chunk = &CHUNKS[k];
                chunk.base.store(piece as usize, Ordering::Relaxed);
                chunk.len.store(len, Ordering::Relaxed);
                chunk.pinned.store(locked, Ordering::Relaxed);
                chunk.pool.store(true, Ordering::Relaxed);
                chunk.ready.store(true, Ordering::Release);
                let start = piece as usize;
                lists().pool.put(start, start + len, |_| false);
            }
        },
    )?;
    report.seconds = t.elapsed().as_secs_f64();
    POOL_BASE.store(base as usize, Ordering::Relaxed);
    POOL_LEN.store(bytes, Ordering::Relaxed);
    POOL_LOCKED.store(report.locked, Ordering::Relaxed);
    LOCK_NANOS.store(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    POOL_READY.store(true, Ordering::Release);
    Some(report)
}

#[cfg(target_os = "linux")]
const HUGE_PAGE: usize = 2 << 20;
#[cfg(target_os = "linux")]
const MAX_TOUCH_THREADS: usize = 16;

#[cfg(target_os = "linux")]
type PoolAdvice = fn(*mut u8, usize) -> std::io::Result<()>;

fn lock_mapping(
    bytes: usize,
    piece_bytes: usize,
    #[cfg(target_os = "linux")] advise: Option<PoolAdvice>,
    mut record: impl FnMut(*mut u8, usize, bool),
) -> Option<(*mut u8, PoolLocked)> {
    let mapping = Instant::now();
    let map_bytes = bytes;
    #[cfg(target_os = "linux")]
    let map_bytes = if advise.is_some() {
        bytes
            .checked_add(HUGE_PAGE)
            .filter(|&n| n <= isize::MAX as usize)?
    } else {
        map_bytes
    };
    // Mapped here, not taken from the global allocator, so the allocator's
    // own figures count only what the arenas hand out of it, as they would
    // count the same allocations without the pool.
    // SAFETY: a fresh private anonymous mapping, never unmapped (its pieces
    // stay locked and handed out for the process's life).
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if base == libc::MAP_FAILED {
        return None;
    }
    let base = base.cast::<u8>();
    let mut report = PoolLocked {
        bytes: bytes as u64,
        map_seconds: mapping.elapsed().as_secs_f64(),
        ..PoolLocked::default()
    };
    #[cfg(target_os = "linux")]
    let base = if let Some(advise) = advise {
        // SAFETY: the extra 2 MiB leave room to align within the mapping.
        let aligned = unsafe { base.add(base.align_offset(HUGE_PAGE)) };
        if let Err(err) = advise(aligned, bytes) {
            eprintln!("PINNED POOL MADV_HUGEPAGE refused: {err}");
        }
        report.map_seconds = mapping.elapsed().as_secs_f64();
        let touch = Instant::now();
        // SAFETY: the anonymous mapping is zeroed and exclusively ours. The
        // aligned range lies inside it and fits in a slice.
        report.touch_threads =
            first_touch(unsafe { std::slice::from_raw_parts_mut(aligned, bytes) });
        report.touch_seconds = touch.elapsed().as_secs_f64();
        let smaps = Instant::now();
        report.huge_page_bytes = huge_page_bytes(aligned, bytes, base, map_bytes);
        report.smaps_seconds = smaps.elapsed().as_secs_f64();
        aligned
    } else {
        base
    };
    let register = Instant::now();
    for at in (0..bytes).step_by(piece_bytes) {
        let len = piece_bytes.min(bytes - at);
        // SAFETY: inside the pool's allocation.
        let piece = unsafe { base.add(at) };
        let locked = lock(piece, len);
        record(piece, len, locked);
        report.pieces += 1;
        if locked {
            report.locked += len as u64;
        } else {
            report.refused += 1;
        }
    }
    report.register_seconds = register.elapsed().as_secs_f64();
    Some((base, report))
}

#[cfg(target_os = "linux")]
fn advise_huge_pages(base: *mut u8, bytes: usize) -> std::io::Result<()> {
    // SAFETY: the aligned pool is a live, private anonymous mapping.
    if unsafe { libc::madvise(base.cast(), bytes, libc::MADV_HUGEPAGE) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn first_touch(pool: &mut [u8]) -> usize {
    let huge_pages = pool.len().div_ceil(HUGE_PAGE);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let threads = threads.min(MAX_TOUCH_THREADS).min(huge_pages);
    let ranges = pool.chunks_mut(huge_pages.div_ceil(threads) * HUGE_PAGE);
    let threads = ranges.len();
    std::thread::scope(|scope| {
        for range in ranges {
            scope.spawn(move || {
                for byte in range.iter_mut().step_by(4096) {
                    // SAFETY: each worker owns its range. Keep the zero write
                    // so the page faults in without changing what jemalloc sees.
                    unsafe { std::ptr::write_volatile(byte, 0) };
                }
            });
        }
    });
    threads
}

#[cfg(target_os = "linux")]
fn huge_page_bytes(aligned: *mut u8, bytes: usize, base: *mut u8, map_bytes: usize) -> Option<u64> {
    use std::io::{BufRead, BufReader};

    let vma = |base: *mut u8, len| format!("{:x}-{:x} ", base.addr(), base.addr() + len);
    let pool = vma(aligned, bytes);
    // If the advice was refused, the VMA can include the untouched padding.
    let mapped = vma(base, map_bytes);
    let mut smaps = BufReader::new(std::fs::File::open("/proc/self/smaps").ok()?);
    let mut line = String::new();
    let mut found = false;
    while smaps.read_line(&mut line).ok()? != 0 {
        if found && let Some(kib) = line.strip_prefix("AnonHugePages:") {
            return kib
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
                .map(|n| n * 1024);
        }
        found |= line.starts_with(&pool) || line.starts_with(&mapped);
        line.clear();
    }
    None
}

/// The pool's bytes no allocation holds: resident from the lock on (the driver
/// faulted them in) and spoken for, the memory a block's later allocations take
/// instead of growing the heap. That is the part never handed out and the
/// part the arenas hold free (handed out, then freed, or kept between their
/// extents), and what their allocations hold past what was asked of them
/// ([`touched`]), which pageable memory would not have faulted in. A decision
/// on the host's memory that forecasts that growth takes these off its
/// reading, or it counts them twice. 0 without a pool.
pub fn unused_bytes() -> u64 {
    if !netting() {
        return 0;
    }
    let len = POOL_LEN.load(Ordering::Relaxed) as u64;
    let held = live_bytes()
        .map(touched)
        .unwrap_or(CARVED.load(Ordering::Relaxed) as u64);
    len.saturating_sub(held.min(len))
}

/// What `live` bytes of the arenas' allocations would hold of pageable
/// memory: the part their producers asked for. jemalloc rounds a large
/// allocation up to its size class (up to a quarter over), and every page of
/// the pool is resident from its lock on, so `live` counts the rounding that
/// pageable memory never faults in. The rounding is the arenas' own so far,
/// asked against given ([`scope`], [`shrink`]).
fn touched(live: u64) -> u64 {
    touched_of(
        live,
        REQUESTED.load(Ordering::Relaxed),
        USABLE.load(Ordering::Relaxed),
    )
}

/// `live` at `requested` of every `usable` byte; `live` itself before any
/// allocation, or where the figures read no rounding.
fn touched_of(live: u64, requested: u64, usable: u64) -> u64 {
    if usable == 0 || requested >= usable {
        return live;
    }
    (live as u128 * requested as u128 / usable as u128) as u64
}

/// The bytes jemalloc gives an allocation of `bytes` (its size class).
fn usable(bytes: usize) -> u64 {
    // SAFETY: `nallocx` only computes a size.
    match unsafe { jem::nallocx(bytes, 0) } {
        0 => bytes as u64,
        n => n as u64,
    }
}

/// The least tail [`shrink`] gives back: below it a list keeps its capacity.
pub const SHRINK_LEAST: usize = 64 << 10;

/// A list in the pool gives its untouched tail back once nothing grows it:
/// the capacity past its length is pool it holds and never writes, which
/// pageable memory would never fault in. Shrunk in place (jemalloc splits the
/// extent, and the tail goes back to the list's arena as free pool), it then
/// holds its length's size class. A list outside the pool, or with less than
/// [`SHRINK_LEAST`] past its length, is left as it is. The bytes given back.
pub fn shrink<T>(list: &mut Vec<T>) -> u64 {
    let size = std::mem::size_of::<T>();
    let old = list.capacity() * size;
    let len = list.len() * size;
    if size == 0
        || old - len < SHRINK_LEAST
        || !POOL_READY.load(Ordering::Acquire)
        || !is_pinned(list.as_ptr().cast(), old)
    {
        return 0;
    }
    let before = list.as_ptr();
    list.shrink_to_fit();
    let after = list.capacity() * size;
    let in_place = after > 0 && list.as_ptr() == before;
    // The list asked for `old` bytes; now for its length, or for nothing of
    // the pool where the allocator moved it out (or freed an empty one).
    let sub = |at: &AtomicU64, bytes: u64| {
        let _ = at.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_sub(bytes))
        });
    };
    sub(&REQUESTED, old as u64);
    sub(&USABLE, usable(old));
    if in_place {
        REQUESTED.fetch_add(after as u64, Ordering::Relaxed);
        USABLE.fetch_add(usable(after), Ordering::Relaxed);
    } else if after > 0 {
        SHRINK_MOVED.fetch_add(1, Ordering::Relaxed);
    }
    let back = (old - after) as u64;
    SHRINKS.fetch_add(1, Ordering::Relaxed);
    SHRUNK_BYTES.fetch_add(back, Ordering::Relaxed);
    back
}

/// What the arenas hold and no allocation does: free memory of the pool, and
/// what they took past it. Both are resident in jemalloc's figures, and both
/// serve the block's later allocations, so a reading that forecasts the
/// allocator's growth takes them off, as the host's readings take
/// [`unused_bytes`] off. A decision on a purge reads
/// [`unreturnable_free_bytes`] instead. 0 without a pool, after
/// [`retire_netting`], or where jemalloc keeps no figures.
pub fn arena_free_bytes() -> u64 {
    if !netting() {
        return 0;
    }
    let (Some(arenas), Some(live)) = (arenas_if_made(), live_bytes().map(touched)) else {
        return 0;
    };
    let mut resident = 0u64;
    for id in arenas.all() {
        let Ok(name) = std::ffi::CString::new(format!("stats.arenas.{id}.resident")) else {
            return 0;
        };
        let mut bytes = 0usize;
        let mut len = std::mem::size_of::<usize>();
        // SAFETY: the statistic is a `size_t`; the name is NUL-terminated.
        let rc = unsafe {
            jem::mallctl(
                name.as_ptr(),
                (&raw mut bytes).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return 0;
        }
        resident += bytes as u64;
    }
    resident.saturating_sub(live)
}

/// The arenas' free pages that jemalloc counts resident and a purge cannot
/// return: their dirty pages less what is resident outside the pool. The
/// dirty pages leave out what a live allocation holds, its rounding included.
/// Resident pages outside the pool are read from the system (jemalloc does not
/// say where an arena's free pages lie), live ones too: while allocations
/// outside the pool are live this can read low, never high. Of the last
/// statistics refresh, so that it goes with the caller's own reading. 0
/// without a pool, after [`retire_netting`], or where jemalloc keeps no figures.
pub fn unreturnable_free_bytes() -> u64 {
    if !netting() {
        return 0;
    }
    let dirty = arenas_if_made().and_then(|arenas| {
        let page = control::<usize>("arenas.page")?;
        let mut pages = 0;
        for id in arenas.all() {
            pages += control::<usize>(&format!("stats.arenas.{id}.pdirty"))?;
        }
        Some((pages * page) as u64)
    });
    match dirty {
        None | Some(0) => 0,
        Some(dirty) => dirty.saturating_sub(overflow_resident_bytes()),
    }
}

/// How many times jemalloc's statistics were refreshed, without a refresh.
pub fn stats_epoch() -> Option<u64> {
    control("epoch")
}

/// A jemalloc control's value; `T` is the control's own type.
fn control<T: Default>(name: &str) -> Option<T> {
    let name = std::ffi::CString::new(name).ok()?;
    let (mut value, mut len) = (T::default(), std::mem::size_of::<T>());
    // SAFETY: jemalloc writes at most `len` bytes, and refuses a `len` that is
    // not the control's size; the name is NUL-terminated.
    let rc = unsafe {
        jem::mallctl(
            name.as_ptr(),
            (&raw mut value).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then_some(value)
}

/// The resident bytes of the extents the default hooks made for the arenas;
/// all the arenas ever took of them when an extent was not recorded
/// ([`MAX_CHUNKS`]).
fn overflow_resident_bytes() -> u64 {
    let n = NCHUNKS.load(Ordering::Acquire);
    if n > MAX_CHUNKS {
        return SPILLED_BYTES.load(Ordering::Relaxed);
    }
    CHUNKS[..n]
        .iter()
        .filter(|c| c.ready.load(Ordering::Acquire) && !c.pool.load(Ordering::Relaxed))
        .map(|c| {
            resident_of(
                c.base.load(Ordering::Relaxed),
                c.len.load(Ordering::Relaxed),
            )
        })
        .sum()
}

/// How many of the mapped, page-aligned `len` bytes from `at` are resident.
/// A range the system will not answer for counts whole.
#[cfg(target_os = "linux")]
fn resident_of(at: usize, len: usize) -> u64 {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
    let mut pages = [0u8; 1 << 14];
    let mut resident = 0;
    for start in (at..at + len).step_by(pages.len() * page) {
        let bytes = (at + len - start).min(pages.len() * page);
        // SAFETY: `mincore` reads no memory of the range, and `pages` has a
        // byte for each of its pages.
        let rc = unsafe { libc::mincore(start as *mut c_void, bytes, pages.as_mut_ptr().cast()) };
        resident += match rc {
            0 => {
                let pages = &pages[..bytes.div_ceil(page)];
                pages.iter().filter(|&&p| p & 1 != 0).count() * page
            }
            _ => bytes,
        };
    }
    resident as u64
}

#[cfg(not(target_os = "linux"))]
fn resident_of(_at: usize, len: usize) -> u64 {
    len as u64
}

/// The block's prove is over: the pool's free bytes stop being room for its
/// allocations (nothing after the base allocates from it), so the host's
/// readings count them again, as the memory they are.
pub fn retire_netting() {
    NETTING_RETIRED.store(true, Ordering::Release);
}

fn netting() -> bool {
    POOL_READY.load(Ordering::Acquire) && !NETTING_RETIRED.load(Ordering::Acquire)
}

static NETTING_RETIRED: AtomicBool = AtomicBool::new(false);

/// What the arenas' allocations hold of the pool now, from jemalloc's own
/// figures (refreshed first); `None` where jemalloc keeps none (built without
/// its statistics) or the arenas were never made.
fn live_bytes() -> Option<u64> {
    let arenas = arenas_if_made()?;
    // SAFETY: `epoch` takes and gives back a `u64`; each statistic is a
    // `size_t`, and every name is NUL-terminated.
    unsafe {
        let mut epoch = 1u64;
        let mut len = std::mem::size_of::<u64>();
        if jem::mallctl(
            c"epoch".as_ptr(),
            (&raw mut epoch).cast(),
            &mut len,
            (&raw mut epoch).cast(),
            len,
        ) != 0
        {
            return None;
        }
        let mut held = 0u64;
        for id in arenas.all() {
            for kind in ["small", "large"] {
                let name =
                    std::ffi::CString::new(format!("stats.arenas.{id}.{kind}.allocated")).ok()?;
                let mut bytes = 0usize;
                let mut len = std::mem::size_of::<usize>();
                if jem::mallctl(
                    name.as_ptr(),
                    (&raw mut bytes).cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                ) != 0
                {
                    return None;
                }
                held += bytes as u64;
            }
        }
        Some(held)
    }
}

static POOL_TRIED: AtomicBool = AtomicBool::new(false);
static POOL_READY: AtomicBool = AtomicBool::new(false);
static POOL_BASE: AtomicUsize = AtomicUsize::new(0);
static POOL_LEN: AtomicUsize = AtomicUsize::new(0);
/// Bytes of the pool the arenas have now.
static CARVED: AtomicUsize = AtomicUsize::new(0);

/// What the pool did so far in this process.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// The pool's bytes, and those the driver locked.
    pub pool_bytes: u64,
    pub locked_bytes: u64,
    /// Seconds locking it took.
    pub lock_seconds: f64,
    /// Bytes of the pool the arenas have now (taken and not given back), and
    /// all the pageable bytes they ever took once it was spent, those given back
    /// and taken again included.
    pub carved_bytes: u64,
    pub spilled_bytes: u64,
    /// Bytes [`note_upload`] saw, and how many of them came from the pool.
    pub upload_bytes: u64,
    pub upload_pinned: u64,
    /// The most bytes allocated in a scope and not yet uploaded at once: about
    /// what a pool that is reused after each upload would have to hold.
    pub pending_most: u64,
    /// What the arenas' allocations hold of the pool now, from jemalloc's own
    /// figures; `None` where it keeps none (then [`unused_bytes`] reads the
    /// pool less what was ever handed out).
    pub held_bytes: Option<u64>,
    /// Bytes the scopes asked for and the size classes jemalloc gave them
    /// ([`touched`]), lists at their lengths once shrunk.
    pub requested_bytes: u64,
    pub usable_bytes: u64,
    /// Lists [`shrink`] gave a tail back, the bytes, and how many of them the
    /// allocator moved out of the pool instead of shrinking in place.
    pub shrinks: u64,
    pub shrunk_bytes: u64,
    pub shrink_moved: u64,
}

pub fn stats() -> Stats {
    Stats {
        pool_bytes: POOL_LEN.load(Ordering::Relaxed) as u64,
        locked_bytes: POOL_LOCKED.load(Ordering::Relaxed),
        lock_seconds: LOCK_NANOS.load(Ordering::Relaxed) as f64 * 1e-9,
        carved_bytes: CARVED.load(Ordering::Relaxed) as u64,
        spilled_bytes: SPILLED_BYTES.load(Ordering::Relaxed),
        upload_bytes: UPLOAD_BYTES.load(Ordering::Relaxed),
        upload_pinned: UPLOAD_PINNED.load(Ordering::Relaxed),
        pending_most: PENDING_MOST.load(Ordering::Relaxed),
        held_bytes: live_bytes(),
        requested_bytes: REQUESTED.load(Ordering::Relaxed),
        usable_bytes: USABLE.load(Ordering::Relaxed),
        shrinks: SHRINKS.load(Ordering::Relaxed),
        shrunk_bytes: SHRUNK_BYTES.load(Ordering::Relaxed),
        shrink_moved: SHRINK_MOVED.load(Ordering::Relaxed),
    }
}

static POOL_LOCKED: AtomicU64 = AtomicU64::new(0);
static LOCK_NANOS: AtomicU64 = AtomicU64::new(0);
static SPILLED_BYTES: AtomicU64 = AtomicU64::new(0);
static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static UPLOAD_PINNED: AtomicU64 = AtomicU64::new(0);
static PENDING: AtomicU64 = AtomicU64::new(0);
static PENDING_MOST: AtomicU64 = AtomicU64::new(0);
static REQUESTED: AtomicU64 = AtomicU64::new(0);
static USABLE: AtomicU64 = AtomicU64::new(0);
static SHRINKS: AtomicU64 = AtomicU64::new(0);
static SHRUNK_BYTES: AtomicU64 = AtomicU64::new(0);
static SHRINK_MOVED: AtomicU64 = AtomicU64::new(0);

// ── The free ranges ─────────────────────────────────────────────────────────

/// The free ranges a list holds; one more is refused, and stays with the arena
/// that gives it.
const MAX_RANGES: usize = 1 << 12;

/// Free address ranges, `(start, end)`, in address order.
struct Ranges {
    len: usize,
    at: [(usize, usize); MAX_RANGES],
}

impl Ranges {
    const fn new() -> Self {
        Self {
            len: 0,
            at: [(0, 0); MAX_RANGES],
        }
    }

    /// `size` bytes at `alignment` from the first range that can give them and
    /// still have some left after them; `None` when no range can.
    ///
    /// The bytes left keep two arenas' extents from being merged. jemalloc
    /// marks the first extent of what a hook hands out, and joins a free extent
    /// to the one before it, or grows an allocation in place into the one after
    /// it, unless the later of the two carries that mark; with `retain` on it
    /// does not compare their arenas. An arena can give back the front of what
    /// it was handed and keep the rest, whose first extent has no mark. If the
    /// front then went to another arena up to its last byte, the two would
    /// touch and could be joined. So nothing handed out reaches the end of its
    /// range, and an extent of another arena that starts right after one is
    /// always the first of its own.
    fn take(&mut self, size: usize, alignment: usize) -> Option<usize> {
        for k in 0..self.len {
            let (start, end) = self.at[k];
            let at = start.checked_next_multiple_of(alignment.max(1))?;
            if at.checked_add(size)? >= end {
                continue;
            }
            if at == start {
                self.at[k].0 = at + size;
            } else if self.len < MAX_RANGES {
                self.at.copy_within(k..self.len, k + 1);
                self.at[k].1 = at;
                self.at[k + 1].0 = at + size;
                self.len += 1;
            } else {
                continue;
            }
            return Some(at);
        }
        None
    }

    /// `start..end` is free, joined to the ranges it touches where `joins` says
    /// they can be one across the address between them. `false`, and nothing
    /// changed, when the list has no room for it.
    fn put(&mut self, start: usize, end: usize, joins: impl Fn(usize) -> bool) -> bool {
        let k = self.at[..self.len].partition_point(|&(at, _)| at < start);
        let before = k > 0 && self.at[k - 1].1 == start && joins(start);
        let after = k < self.len && self.at[k].0 == end && joins(end);
        match (before, after) {
            (true, true) => {
                self.at[k - 1].1 = self.at[k].1;
                self.at.copy_within(k + 1..self.len, k);
                self.len -= 1;
            }
            (true, false) => self.at[k - 1].1 = end,
            (false, true) => self.at[k].0 = start,
            (false, false) if self.len < MAX_RANGES => {
                self.at.copy_within(k..self.len, k + 1);
                self.at[k] = (start, end);
                self.len += 1;
            }
            (false, false) => return false,
        }
        true
    }
}

/// What the hooks have to hand out before they ask the default ones.
struct Lists {
    /// The pool's.
    pool: Ranges,
    /// Of the extents the default hooks made: pages returned, zeros when read.
    overflow: Ranges,
    /// Where the part of the pool no arena ever had begins: zeros from there on.
    fresh: usize,
}

static LISTS: Mutex<Lists> = Mutex::new(Lists {
    pool: Ranges::new(),
    overflow: Ranges::new(),
    fresh: 0,
});

fn lists() -> MutexGuard<'static, Lists> {
    LISTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether two free ranges that meet at `at` can be one: inside one chunk.
fn joins(at: usize) -> bool {
    may_merge(at - 1, at + 1)
}

/// The bytes of the largest range the pool has free, for a test.
#[doc(hidden)]
pub fn largest_free_range() -> usize {
    let lists = lists();
    let ranges = &lists.pool.at[..lists.pool.len];
    ranges.iter().map(|(at, end)| end - at).max().unwrap_or(0)
}

/// An extent of `size` bytes at `alignment` from the pool, inside one piece,
/// and whether it is still all zeros; `None` when the pool cannot give it.
fn carve(size: usize, alignment: usize) -> Option<(usize, bool)> {
    let mut lists = lists();
    let at = lists.pool.take(size, alignment)?;
    let zeros = at >= lists.fresh;
    lists.fresh = lists.fresh.max(at + size);
    CARVED.fetch_add(size, Ordering::Relaxed);
    Some((at, zeros))
}

// ── The arenas ──────────────────────────────────────────────────────────────

struct Arenas {
    ids: [u32; ARENAS],
    /// [`PoolClass::ExecLogs`]'s arena.
    logs: u32,
    /// jemalloc's thread-cache ceiling: an allocation at or under it can come
    /// from a cache of any arena, and never binds.
    tcache_max: usize,
}

impl Arenas {
    /// Every arena of the pool's: the shared ones and the logs'.
    fn all(&self) -> impl Iterator<Item = u32> + '_ {
        self.ids.iter().copied().chain(std::iter::once(self.logs))
    }
}

/// The arenas, made at the first scope with the pool locked; `None` when
/// jemalloc would not make them.
fn arenas() -> Option<&'static Arenas> {
    ARENAS_MADE.get_or_init(make_arenas).as_ref()
}

/// The arenas when a scope made them already, without making them.
fn arenas_if_made() -> Option<&'static Arenas> {
    ARENAS_MADE.get().and_then(Option::as_ref)
}

static ARENAS_MADE: OnceLock<Option<Arenas>> = OnceLock::new();

fn make_arenas() -> Option<Arenas> {
    // SAFETY: each control is read or written with a value of its own type
    // and size, and every name is NUL-terminated.
    unsafe {
        let mut defaults: *mut jem::extent_hooks_t = std::ptr::null_mut();
        let mut len = std::mem::size_of::<*mut jem::extent_hooks_t>();
        let rc = jem::mallctl(
            c"arena.0.extent_hooks".as_ptr(),
            (&raw mut defaults).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        );
        if rc != 0 || defaults.is_null() {
            return None;
        }
        DEFAULT_HOOKS.store(defaults, Ordering::Release);
        let mut tcache_max = 0usize;
        let mut len = std::mem::size_of::<usize>();
        let rc = jem::mallctl(
            c"arenas.tcache_max".as_ptr(),
            (&raw mut tcache_max).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        );
        if rc != 0 {
            return None;
        }
        let mut made = [0u32; ARENAS + 1];
        for id in &mut made {
            let mut hooks = HOOKS.0.get();
            let mut len = std::mem::size_of::<u32>();
            let rc = jem::mallctl(
                c"arenas.create".as_ptr(),
                (id as *mut u32).cast(),
                &mut len,
                (&raw mut hooks).cast(),
                std::mem::size_of::<*mut jem::extent_hooks_t>(),
            );
            if rc != 0 {
                return None;
            }
            never_decay(*id);
        }
        let mut ids = [0u32; ARENAS];
        ids.copy_from_slice(&made[..ARENAS]);
        Some(Arenas {
            ids,
            logs: made[ARENAS],
            tcache_max,
        })
    }
}

/// No decay in `arena`: its free pages go back only at an explicit purge.
/// Whether jemalloc took both settings.
fn never_decay(arena: u32) -> bool {
    let never = |knob: &str| {
        let Ok(name) = std::ffi::CString::new(format!("arena.{arena}.{knob}")) else {
            return false;
        };
        let mut never: isize = -1;
        // SAFETY: the control takes an `ssize_t`; the name is NUL-terminated.
        let rc = unsafe {
            jem::mallctl(
                name.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                (&raw mut never).cast(),
                std::mem::size_of::<isize>(),
            )
        };
        rc == 0
    };
    never("dirty_decay_ms") & never("muzzy_decay_ms")
}

/// This thread's arena, as jemalloc has it.
fn thread_arena() -> Option<u32> {
    let mut arena = 0u32;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: `thread.arena` reads an `unsigned`.
    let rc = unsafe {
        jem::mallctl(
            c"thread.arena".as_ptr(),
            (&raw mut arena).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then_some(arena)
}

fn set_thread_arena(mut arena: u32) -> bool {
    // SAFETY: `thread.arena` takes an `unsigned`.
    let rc = unsafe {
        jem::mallctl(
            c"thread.arena".as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            (&raw mut arena).cast(),
            std::mem::size_of::<u32>(),
        )
    };
    rc == 0
}

/// A number for this thread, handed out in turn: which arena it binds to.
fn thread_slot() -> usize {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    thread_local! {
        static SLOT: Cell<u32> = const { Cell::new(u32::MAX) };
    }
    SLOT.with(|slot| {
        if slot.get() == u32::MAX {
            slot.set(NEXT.fetch_add(1, Ordering::Relaxed));
        }
        slot.get() as usize
    })
}

// ── Page-locking (the pool's, once) ─────────────────────────────────────────

/// The context the pool is locked under.
static CONTEXT: AtomicPtr<sys::CUctx_st> = AtomicPtr::new(std::ptr::null_mut());

/// How a piece is page-locked: the driver, or a test's stand-in.
type Lock = fn(*mut u8, usize) -> bool;

static LOCK: AtomicUsize = AtomicUsize::new(0);

fn lock(ptr: *mut u8, len: usize) -> bool {
    match LOCK.load(Ordering::Acquire) {
        0 => driver_lock(ptr, len),
        // SAFETY: only `set_lock` stores here, and it stores a `Lock`.
        f => unsafe { std::mem::transmute::<usize, Lock>(f)(ptr, len) },
    }
}

/// A stand-in for the driver's page-locking, for tests without a card.
#[doc(hidden)]
pub fn set_lock(lock: Lock) {
    LOCK.store(lock as usize, Ordering::Release);
}

fn driver_lock(ptr: *mut u8, len: usize) -> bool {
    crate::device::poison_check("cuMemHostRegister (pinned pool)");
    let context = CONTEXT.load(Ordering::Acquire);
    // SAFETY: `ptr..ptr + len` is a piece of the pool's own allocation, which
    // is never freed; the context is the backend's.
    unsafe {
        sys::cuCtxSetCurrent(context) == sys::CUresult::CUDA_SUCCESS
            && sys::cuMemHostRegister_v2(ptr.cast(), len, sys::CU_MEMHOSTREGISTER_PORTABLE)
                == sys::CUresult::CUDA_SUCCESS
    }
}

// ── The extents ─────────────────────────────────────────────────────────────

/// An extent the hooks hand jemalloc from: a piece of the pool, or one the
/// default hooks made. `ready` publishes the other four.
struct Chunk {
    base: AtomicUsize,
    len: AtomicUsize,
    pinned: AtomicBool,
    pool: AtomicBool,
    ready: AtomicBool,
}

impl Chunk {
    const fn new() -> Self {
        Self {
            base: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
            pinned: AtomicBool::new(false),
            pool: AtomicBool::new(false),
            ready: AtomicBool::new(false),
        }
    }
}

static CHUNKS: [Chunk; MAX_CHUNKS] = [const { Chunk::new() }; MAX_CHUNKS];
static NCHUNKS: AtomicUsize = AtomicUsize::new(0);

/// The chunk `at` lies in.
fn chunk_of(at: usize) -> Option<usize> {
    let n = NCHUNKS.load(Ordering::Acquire).min(MAX_CHUNKS);
    (0..n).find(|&k| {
        let chunk = &CHUNKS[k];
        chunk.ready.load(Ordering::Acquire) && {
            let base = chunk.base.load(Ordering::Relaxed);
            (base..base + chunk.len.load(Ordering::Relaxed)).contains(&at)
        }
    })
}

/// Whether two adjacent extents may become one: only inside one chunk, so no
/// extent ever spans two pieces locked apart (or the pool and pageable memory).
fn may_merge(a: usize, b_end: usize) -> bool {
    match (chunk_of(a), chunk_of(b_end - 1)) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

// ── The hooks ───────────────────────────────────────────────────────────────

/// The hooks' table, read by jemalloc for the arenas' lifetime.
struct Hooks(std::cell::UnsafeCell<jem::extent_hooks_t>);

// SAFETY: jemalloc only reads the table, and nothing here writes it.
unsafe impl Sync for Hooks {}

static HOOKS: Hooks = Hooks(std::cell::UnsafeCell::new(jem::extent_hooks_t {
    alloc: Some(hook_alloc),
    dalloc: Some(hook_dalloc),
    destroy: Some(hook_destroy),
    // Committed from the start and never decommitted. A purge leaves the pool
    // alone: a locked page stays the page the driver locked.
    commit: None,
    decommit: None,
    purge_lazy: None,
    purge_forced: Some(hook_purge_forced),
    split: Some(hook_split),
    merge: Some(hook_merge),
}));

/// jemalloc's own hooks, which map memory once the pool is spent.
static DEFAULT_HOOKS: AtomicPtr<jem::extent_hooks_t> = AtomicPtr::new(std::ptr::null_mut());

/// An extent from the pool, then from what the arenas gave back of the default
/// hooks' extents, then from the default hooks. jemalloc first asks for a step
/// larger than the extent it needs, without asking for committed memory, and
/// for the extent itself when that is refused. The step is always refused: the
/// arena would keep the part it does not use for good, where a purge does not
/// reach it.
unsafe extern "C" fn hook_alloc(
    _hooks: *mut jem::extent_hooks_t,
    new_addr: *mut c_void,
    size: usize,
    alignment: usize,
    zero: *mut bool,
    commit: *mut bool,
    arena_ind: u32,
) -> *mut c_void {
    // SAFETY: jemalloc's in and out-parameters, valid for the call.
    let (zero, commit) = unsafe { (&mut *zero, &mut *commit) };
    // How jemalloc 5.3.0 asks for a step (`extent_grow_retained`), and nothing
    // else does. It is no part of the hooks' documented contract: should an
    // update change it, `tests/pool_hand_back.rs` fails.
    if !*commit {
        return std::ptr::null_mut();
    }
    // An extent where jemalloc asks for it is never on the lists.
    if new_addr.is_null() {
        if let Some((at, zeros)) = carve(size, alignment) {
            if *zero && !zeros {
                // SAFETY: the extent is mapped, writable and no one else's.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, size) };
            }
            *zero |= zeros;
            return at as *mut c_void;
        }
        if let Some(at) = lists().overflow.take(size, alignment) {
            SPILLED_BYTES.fetch_add(size as u64, Ordering::Relaxed);
            *zero = true;
            return at as *mut c_void;
        }
    }
    let defaults = DEFAULT_HOOKS.load(Ordering::Acquire);
    // Always more than the extent, so that its own size can come from the list
    // again ([`Ranges::take`]).
    let mut step = if new_addr.is_null() {
        (size + alignment).max(OVERFLOW_STEP)
    } else {
        size
    };
    let mut ptr = std::ptr::null_mut();
    // SAFETY: the default table is jemalloc's static one, and its `alloc` is
    // called with the arguments jemalloc gave this one, the size raised to a
    // step.
    unsafe {
        let Some(alloc) = defaults.as_ref().and_then(|d| d.alloc) else {
            return ptr;
        };
        // Where the system refuses a step, the extent alone may still fit.
        for bytes in [step, size] {
            if ptr.is_null() {
                ptr = alloc(
                    defaults, new_addr, bytes, alignment, zero, commit, arena_ind,
                );
                step = bytes;
            }
        }
    }
    if ptr.is_null() {
        return ptr;
    }
    SPILLED_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    let k = NCHUNKS.fetch_add(1, Ordering::AcqRel);
    if k < MAX_CHUNKS {
        let chunk = &CHUNKS[k];
        chunk.base.store(ptr as usize, Ordering::Relaxed);
        chunk.len.store(step, Ordering::Relaxed);
        chunk.ready.store(true, Ordering::Release);
        if step > size && *zero {
            let at = ptr as usize;
            lists().overflow.put(at + size, at + step, joins);
        }
    }
    ptr
}

/// A purge gives a free extent back (jemalloc also purges an arena when the last
/// thread bound to it leaves, so at the end of most scopes): it goes on its
/// list, for any arena, and its addresses stay mapped. An extent outside the
/// pool goes there only once its pages went back to the system, so that the
/// list never holds memory. Refused (`true`), and kept by its arena, when they
/// did not, when the extent was not recorded, or when the list is full.
unsafe extern "C" fn hook_dalloc(
    hooks: *mut jem::extent_hooks_t,
    addr: *mut c_void,
    size: usize,
    _committed: bool,
    arena_ind: u32,
) -> bool {
    let at = addr as usize;
    if in_pool(at, size) {
        // Counted under the lock, as [`carve`] counts.
        let mut lists = lists();
        let taken = lists.pool.put(at, at + size, joins);
        if taken {
            CARVED.fetch_sub(size, Ordering::Relaxed);
        }
        return !taken;
    }
    // SAFETY: the extent is free and jemalloc's to give, as at a purge.
    if chunk_of(at).is_none() || unsafe { hook_purge_forced(hooks, addr, size, 0, size, arena_ind) }
    {
        return true;
    }
    !lists().overflow.put(at, at + size, joins)
}

/// Whether any of `len` bytes from `at` lie in the pool, locked or not.
fn in_pool(at: usize, len: usize) -> bool {
    let base = POOL_BASE.load(Ordering::Relaxed);
    at < base + POOL_LEN.load(Ordering::Relaxed) && base < at + len
}

/// Asks the default hooks to return a free extent's pages; where they do, its
/// addresses stay mapped and read as zeros, and their refusal (`true`) is
/// passed on. Always refused for the pool: the card keeps the pages it locked,
/// and the addresses must stay theirs.
unsafe extern "C" fn hook_purge_forced(
    _hooks: *mut jem::extent_hooks_t,
    addr: *mut c_void,
    size: usize,
    offset: usize,
    length: usize,
    arena_ind: u32,
) -> bool {
    if in_pool(addr as usize + offset, length) {
        return true;
    }
    let defaults = DEFAULT_HOOKS.load(Ordering::Acquire);
    // SAFETY: as for `hook_alloc`'s call of the default table; an extent
    // outside the pool is one its `alloc` made.
    unsafe {
        match defaults.as_ref().and_then(|d| d.purge_forced) {
            Some(purge) => purge(defaults, addr, size, offset, length, arena_ind),
            None => true,
        }
    }
}

/// Only an arena's destruction, which nothing here asks for: the pool stays,
/// and an extent the default hooks made goes back through them.
unsafe extern "C" fn hook_destroy(
    _hooks: *mut jem::extent_hooks_t,
    addr: *mut c_void,
    size: usize,
    committed: bool,
    arena_ind: u32,
) {
    if chunk_of(addr as usize).is_some_and(|k| CHUNKS[k].pool.load(Ordering::Acquire)) {
        return;
    }
    let defaults = DEFAULT_HOOKS.load(Ordering::Acquire);
    // SAFETY: as for `hook_alloc`'s call of the default table.
    unsafe {
        if let Some(destroy) = defaults.as_ref().and_then(|d| d.destroy) {
            destroy(defaults, addr, size, committed, arena_ind);
        }
    }
}

/// Splitting moves no page: always.
unsafe extern "C" fn hook_split(
    _hooks: *mut jem::extent_hooks_t,
    _addr: *mut c_void,
    _size: usize,
    _size_a: usize,
    _size_b: usize,
    _committed: bool,
    _arena_ind: u32,
) -> bool {
    false
}

/// Refused (`true`) unless both lie in one chunk.
unsafe extern "C" fn hook_merge(
    _hooks: *mut jem::extent_hooks_t,
    addr_a: *mut c_void,
    _size_a: usize,
    addr_b: *mut c_void,
    size_b: usize,
    _committed: bool,
    _arena_ind: u32,
) -> bool {
    !may_merge(addr_a as usize, addr_b as usize + size_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_pool_leaves_room_for_pageable_memory() {
        for (host, pool) in [(112, 30), (120, 30), (64, 16), (48, 12), (32, 8)] {
            assert_eq!(default_pool_gib(Some(host)), pool);
        }
        assert_eq!(default_pool_gib(None), 0);
    }

    /// The arena jemalloc says `ptr` belongs to.
    fn arena_of(ptr: *mut c_void) -> u32 {
        let (mut arena, mut len, mut p) = (0u32, std::mem::size_of::<u32>(), ptr);
        // SAFETY: `arenas.lookup` takes a pointer jemalloc allocated and
        // reads back an `unsigned`.
        let rc = unsafe {
            jem::mallctl(
                c"arenas.lookup".as_ptr(),
                (&raw mut arena).cast(),
                &mut len,
                (&raw mut p).cast(),
                std::mem::size_of::<*mut c_void>(),
            )
        };
        assert_eq!(rc, 0, "arenas.lookup");
        arena
    }

    thread_local! {
        static LOCKED: std::cell::RefCell<Vec<(usize, usize)>> = const {
            std::cell::RefCell::new(Vec::new())
        };
    }

    fn fake_lock(ptr: *mut u8, len: usize) -> bool {
        LOCKED.with_borrow_mut(|pieces| pieces.push((ptr.addr(), len)));
        true
    }

    /// A 2 GiB pool locked by a stand-in for the driver, in this test process.
    fn on() -> &'static Arenas {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            set_lock(fake_lock);
            #[cfg(target_os = "linux")]
            let _ = POOL_PREFAULT.set(false);
            assert_eq!(set_pool_gib_for_tests(2), 2);
            let locked = lock_pool().expect("the pool");
            assert_eq!((locked.pieces, locked.refused), (2, 0));
            assert_eq!(locked.locked, 2 << 30);
            assert_eq!(
                LOCKED.take().iter().map(|&(_, len)| len).sum::<usize>(),
                2 << 30
            );
        });
        arenas().expect("the arenas")
    }

    /// `bytes` from jemalloc on this thread, as the global allocator would ask.
    fn take(bytes: usize) -> *mut c_void {
        // SAFETY: a plain allocation, freed by `give`.
        let ptr = unsafe { jem::mallocx(bytes, 0) };
        assert!(!ptr.is_null());
        ptr
    }

    fn give(ptr: *mut c_void, bytes: usize) {
        // SAFETY: `ptr` came from `take(bytes)`.
        unsafe { jem::sdallocx(ptr, bytes, 0) };
    }

    const PAGE: usize = 4096;

    #[test]
    fn the_pool_is_locked_once_and_only_when_asked() {
        let _ = on();
        assert!(lock_pool().is_none(), "a second lock");
        assert!(!binds(1 << 30, false));
        assert!(!binds(MIN_BYTES - 1, true));
        assert!(binds(MIN_BYTES, true));
    }

    #[cfg(target_os = "linux")]
    fn lock_small_pool(advise: Option<PoolAdvice>) -> PoolLocked {
        const BYTES: usize = 2 * HUGE_PAGE + (1 << 20);
        set_lock(fake_lock);
        let (base, report) =
            lock_mapping(BYTES, HUGE_PAGE, advise, |_, _, _| {}).expect("the pool");
        let start = base.addr();
        let pieces = LOCKED.take();
        assert_eq!(
            pieces,
            [
                (start, HUGE_PAGE),
                (start + HUGE_PAGE, HUGE_PAGE),
                (start + 2 * HUGE_PAGE, 1 << 20)
            ]
        );
        assert_eq!(report.refused, 0);
        if advise.is_some() {
            assert_eq!(start % HUGE_PAGE, 0);
            assert!((1..=3).contains(&report.touch_threads));
            // SAFETY: sysconf has no preconditions.
            let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(PAGE as _) as usize;
            let mut residency = vec![0u8; BYTES / page_bytes];
            // SAFETY: the range is inside the mapping and the vector has a
            // byte for each page.
            assert_eq!(
                unsafe { libc::mincore(base.cast(), BYTES, residency.as_mut_ptr().cast()) },
                0
            );
            assert!(residency.iter().all(|page| page & 1 != 0));
        } else {
            assert_eq!(report.touch_threads, 0);
        }
        report
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prefault_locks_the_same_pieces_as_the_original_path() {
        let old = lock_small_pool(None);
        let new = lock_small_pool(Some(advise_huge_pages));
        assert_eq!((old.pieces, old.locked), (new.pieces, new.locked));
        assert_eq!(new.locked, new.bytes);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prefault_locks_the_pool_even_if_huge_page_advice_is_refused() {
        fn refuse(_base: *mut u8, _bytes: usize) -> std::io::Result<()> {
            Err(std::io::Error::from_raw_os_error(libc::EINVAL))
        }
        let report = lock_small_pool(Some(refuse));
        assert_eq!(report.pieces, 3);
        assert_eq!(report.locked, report.bytes);
    }

    #[test]
    fn a_large_allocation_in_a_scope_comes_from_the_pool_and_one_outside_does_not() {
        let arenas = on();
        let bytes = 8 << 20;
        let inside = {
            let _scope = scope(bytes);
            take(bytes)
        };
        let outside = take(bytes);
        assert!(arenas.ids.contains(&arena_of(inside)));
        assert!(is_pinned(inside.cast(), bytes));
        assert!(!arenas.ids.contains(&arena_of(outside)));
        assert!(!is_pinned(outside.cast(), bytes));
        give(inside, bytes);
        give(outside, bytes);
    }

    #[test]
    fn a_small_allocation_never_binds() {
        let arenas = on();
        let before = thread_arena().expect("the thread's arena");
        let small = {
            let scope = scope(MIN_BYTES - 1);
            assert!(scope.0.is_none());
            assert_eq!(thread_arena(), Some(before));
            take(4096)
        };
        assert!(!arenas.ids.contains(&arena_of(small)));
        give(small, 4096);
    }

    #[test]
    fn a_scope_gives_the_thread_its_arena_back_even_nested() {
        let arenas = on();
        let before = thread_arena().expect("the thread's arena");
        {
            let _outer = scope(MIN_BYTES << 1);
            let bound = thread_arena().expect("bound");
            assert!(arenas.ids.contains(&bound));
            {
                let _inner = scope(MIN_BYTES << 1);
                assert_eq!(thread_arena(), Some(bound));
            }
            assert_eq!(thread_arena(), Some(bound));
        }
        assert_eq!(thread_arena(), Some(before));
    }

    #[test]
    fn a_freed_block_stays_in_the_pool_through_a_purge_and_serves_the_next() {
        let arenas = on();
        let bytes = 16 << 20;
        let first = {
            let _scope = scope(bytes);
            take(bytes)
        };
        let arena = arena_of(first);
        give(first, bytes);
        // The hooks refuse to purge the pool: its pages stay locked and mapped.
        let name = std::ffi::CString::new(format!("arena.{arena}.purge")).expect("a name");
        // SAFETY: a control that takes no value.
        let rc = unsafe {
            jem::mallctl(
                name.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(rc, 0, "arena purge");
        let again = {
            let _scope = scope(bytes);
            take(bytes)
        };
        assert!(arenas.ids.contains(&arena_of(again)));
        assert!(is_pinned(again.cast(), bytes));
        give(again, bytes);
    }

    /// An arena of the test's own, with no decay as the pool's have none, so
    /// no other test takes what it frees and only the explicit purge can
    /// return it. A request larger than a piece never fits the pool: it
    /// overflows. What is freed is looked at by address (`mincore`), never
    /// read.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_purge_returns_the_overflow_and_leaves_the_pool() {
        let _ = on();
        let (mut arena, mut len) = (0u32, std::mem::size_of::<u32>());
        let mut hooks = HOOKS.0.get();
        // SAFETY: `arenas.create` reads a hooks table's address and gives
        // back an `unsigned`.
        let rc = unsafe {
            jem::mallctl(
                c"arenas.create".as_ptr(),
                (&raw mut arena).cast(),
                &mut len,
                (&raw mut hooks).cast(),
                std::mem::size_of::<*mut jem::extent_hooks_t>(),
            )
        };
        assert_eq!(rc, 0, "arenas.create");
        assert!(never_decay(arena));
        for knob in ["dirty_decay_ms", "muzzy_decay_ms"] {
            assert_eq!(control::<isize>(&format!("arena.{arena}.{knob}")), Some(-1));
        }
        let flags = jem::MALLOCX_ARENA(arena as usize) | jem::MALLOCX_TCACHE_NONE;
        let written = 16 << 20;
        let take = |bytes: usize| {
            // SAFETY: a plain allocation of at least `written` bytes.
            unsafe {
                let ptr = jem::mallocx(bytes, flags).cast::<u8>();
                assert!(!ptr.is_null());
                std::ptr::write_bytes(ptr, 0xab, written);
                ptr
            }
        };
        let (pooled, overflow) = (take(written), take(PIECE + 1));
        assert!(is_pinned(pooled, written));
        assert!(!in_pool(overflow as usize, PIECE + 1));
        // The whole system pages written, by address: how many bytes, and how
        // many of them are resident. A probe that fails, fails the test.
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let pages = |ptr: *mut u8| {
            let from = ptr.addr().next_multiple_of(page);
            (from, (ptr.addr() + written) / page * page - from)
        };
        let resident = |(at, len): (usize, usize)| {
            let mut held = vec![0u8; len / page];
            // SAFETY: `mincore` reads no memory of the range, and `held` has
            // a byte for each of its pages.
            let rc = unsafe { libc::mincore(at as *mut c_void, len, held.as_mut_ptr().cast()) };
            assert_eq!(rc, 0, "mincore: {}", std::io::Error::last_os_error());
            held.iter().filter(|&&p| p & 1 != 0).count() * page
        };
        let (pool_pages, overflow_pages) = (pages(pooled), pages(overflow));
        // SAFETY: both came from `take`.
        unsafe {
            jem::sdallocx(pooled.cast(), written, flags);
            jem::sdallocx(overflow.cast(), PIECE + 1, flags);
        }
        assert_eq!(resident(pool_pages), pool_pages.1, "freed, still held");
        assert_eq!(resident(overflow_pages), overflow_pages.1, "and here");
        let name = std::ffi::CString::new(format!("arena.{arena}.purge")).expect("a name");
        // SAFETY: a control that takes no value.
        let rc = unsafe {
            jem::mallctl(
                name.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(rc, 0, "arena purge");
        assert_eq!(resident(pool_pages), pool_pages.1, "the pool's pages stay");
        assert_eq!(resident(overflow_pages), 0, "the overflow's went back");
        // The same extent serves the next request, and its pages can be
        // written again. (jemalloc moves a large allocation's start by a
        // random offset inside the extent's first page.)
        let again = take(PIECE + 1);
        assert_eq!(again.addr() / page, overflow.addr() / page);
        assert_eq!(resident(pages(again)), pages(again).1);
        // SAFETY: `again` came from `take`.
        unsafe { jem::sdallocx(again.cast(), PIECE + 1, flags) };
    }

    #[test]
    fn an_extent_never_spans_two_pieces() {
        let _ = on();
        let base = POOL_BASE.load(Ordering::Relaxed);
        for size in [PAGE, 3 << 20, 64 << 20, 200 << 20] {
            let (at, _) = carve(size, PAGE).expect("room in the pool");
            assert_eq!(
                (at - base) / PIECE,
                (at + size - 1 - base) / PIECE,
                "{size}"
            );
            assert!(is_pinned(at as *const u8, size));
        }
        assert!(carve(PIECE + 1, PAGE).is_none(), "larger than a piece");
    }

    #[test]
    fn the_unused_pool_leaves_out_what_an_allocation_holds() {
        let _ = on();
        let len = POOL_LEN.load(Ordering::Relaxed) as u64;
        let bytes = 32 << 20;
        let taken = {
            let _scope = scope(bytes);
            take(bytes)
        };
        // From jemalloc's figures where it keeps them, else from what was
        // handed out; either way the allocation held is not unused. (Other
        // tests allocate beside this one, so only the bound is exact.)
        if let Some(held) = live_bytes() {
            assert!(held >= bytes as u64, "the arenas hold it: {held}");
        }
        assert!(unused_bytes() <= len - bytes as u64);
        give(taken, bytes);
    }

    #[test]
    fn the_netting_retires_with_the_prove() {
        let _ = on();
        let len = POOL_LEN.load(Ordering::Relaxed) as u64;
        assert!(arena_free_bytes() <= len);
        retire_netting();
        // Process-wide: any test reading these after this one reads 0, which
        // every bound they assert allows.
        assert_eq!(unused_bytes(), 0);
        assert_eq!(arena_free_bytes(), 0);
    }

    #[test]
    fn a_tail_goes_back_to_the_pool_in_place() {
        let arenas = on();
        let bytes = 32 << 20;
        let taken = {
            let _scope = scope(bytes);
            take(bytes)
        };
        let arena = arena_of(taken);
        assert!(arenas.ids.contains(&arena));
        // What `Vec::shrink_to_fit` asks of jemalloc: the same block, split,
        // its head still in the pool and its tail free in the same arena.
        let kept = 24 << 20;
        // SAFETY: `taken` is a live allocation of jemalloc's.
        let shrunk = unsafe { jem::rallocx(taken, kept, 0) };
        assert_eq!(shrunk, taken, "shrunk in place");
        // SAFETY: as above.
        assert_eq!(unsafe { jem::sallocx(shrunk, 0) }, kept);
        assert!(is_pinned(shrunk.cast(), kept));
        let next = {
            let _scope = scope(8 << 20);
            take(8 << 20)
        };
        assert!(is_pinned(next.cast(), 8 << 20));
        give(shrunk, kept);
        give(next, 8 << 20);
    }

    /// The pool's held bytes count what the producers asked for: jemalloc's
    /// size classes round a large allocation up (33 MiB and a byte is given
    /// 40), and the rounding is no memory a pageable allocation faults in.
    #[test]
    fn the_held_pool_counts_what_was_asked_not_its_size_classes() {
        let _ = on();
        assert_eq!(usable(32 << 20), 32 << 20);
        assert_eq!(usable((33 << 20) + 1), 40 << 20);
        assert_eq!(touched_of(40, 33, 40), 33);
        assert_eq!(touched_of(40, 0, 0), 40, "nothing asked yet");
        assert_eq!(touched_of(40, 50, 40), 40, "never above what is held");
        let (asked, given) = (
            REQUESTED.load(Ordering::Relaxed),
            USABLE.load(Ordering::Relaxed),
        );
        let bytes = (33 << 20) + 1;
        let taken = {
            let _scope = scope(bytes);
            take(bytes)
        };
        // Other tests allocate beside this one: only the bounds are exact.
        assert!(REQUESTED.load(Ordering::Relaxed) >= asked + bytes as u64);
        assert!(USABLE.load(Ordering::Relaxed) >= given + (40 << 20));
        assert!(touched_of(40 << 20, bytes as u64, usable(bytes)) < 40 << 20);
        give(taken, bytes);
    }

    /// The first range that fits gives its front, never its last bytes; what
    /// comes back joins what it touches, except where it may not.
    #[test]
    fn free_ranges_are_taken_from_the_front_and_joined_when_given_back() {
        let any = |_: usize| true;
        let mut free = Box::new(Ranges::new());
        assert!(free.put(100, 200, any) && free.put(200, 300, |at| at != 200));
        assert_eq!(free.at[..free.len], [(100, 200), (200, 300)]);
        assert_eq!(free.take(100, 1), None, "nothing would be left after it");
        assert_eq!(free.take(99, 1), Some(100));
        assert_eq!(free.take(40, 1), Some(200));
        assert_eq!(free.take(40, 64), Some(256), "aligned, inside its range");
        assert_eq!(free.at[..free.len], [(199, 200), (240, 256), (296, 300)]);
        assert!(free.put(256, 296, any), "joined on both sides");
        assert!(free.put(150, 199, any), "joined to the one after");
        assert_eq!(free.at[..free.len], [(150, 200), (240, 300)]);
        assert!(free.put(200, 210, |_| false), "touching, kept apart");
        assert_eq!(free.at[..free.len], [(150, 200), (200, 210), (240, 300)]);
    }

    /// A full list refuses a range it cannot join and takes one it can.
    #[test]
    fn a_full_list_of_free_ranges_refuses_one_more() {
        let mut free = Box::new(Ranges::new());
        for k in 0..MAX_RANGES {
            assert!(free.put(10 * k, 10 * k + 5, |_| true));
        }
        let end = 10 * MAX_RANGES;
        assert!(!free.put(end, end + 5, |_| true));
        assert_eq!(free.take(1, 4), Some(0), "a front needs no more room");
        assert_eq!(free.take(1, 6), Some(30), "a middle does: passed over");
        assert!(free.put(5, 10, |_| true), "joined to both sides");
        assert!(free.put(end, end + 5, |_| true));
        assert_eq!(free.len, MAX_RANGES);
    }

    #[test]
    fn merges_stay_inside_one_piece() {
        let _ = on();
        let base = POOL_BASE.load(Ordering::Relaxed);
        assert!(may_merge(base, base + PIECE));
        assert!(!may_merge(base, base + PIECE + 1));
        assert!(!may_merge(base + PIECE - 1, base + PIECE + 1));
    }

    #[test]
    fn uploads_are_counted_and_the_pools_apart() {
        let _ = on();
        let bytes = 2 << 20;
        let locked = {
            let _scope = scope(bytes);
            take(bytes)
        };
        let plain = take(bytes);
        let before = stats();
        note_upload(locked.cast(), bytes);
        note_upload(plain.cast(), bytes);
        let after = stats();
        assert!(after.upload_bytes >= before.upload_bytes + 2 * bytes as u64);
        assert!(after.upload_pinned >= before.upload_pinned + bytes as u64);
        assert!(after.pending_most >= bytes as u64);
        give(locked, bytes);
        give(plain, bytes);
    }

    /// The tally by source: an upload under a source counts there, and as the
    /// pool's when its bytes lie in it; an untagged one counts under the
    /// thread's [`with_source`], else under `other`.
    #[test]
    fn uploads_are_counted_by_source_and_the_pools_apart() {
        let _ = on();
        let bytes = 2 << 20;
        let locked = {
            let _scope = scope(bytes);
            take(bytes)
        };
        let plain = take(bytes);
        let at = |s: UploadSource| {
            let all = upload_sources();
            let (_, b, p) = all[s as usize];
            assert_eq!(all[s as usize].0, s);
            (b, p)
        };
        let (logs_b, logs_p) = at(UploadSource::CpuLogs);
        let (narrow_b, narrow_p) = at(UploadSource::Narrow);
        with_source(UploadSource::CpuLogs, || note_upload(locked.cast(), bytes));
        note_upload_from(UploadSource::Narrow, plain.cast(), bytes);
        let (logs_b2, logs_p2) = at(UploadSource::CpuLogs);
        let (narrow_b2, narrow_p2) = at(UploadSource::Narrow);
        assert!(logs_b2 >= logs_b + bytes as u64 && logs_p2 >= logs_p + bytes as u64);
        assert!(narrow_b2 >= narrow_b + bytes as u64);
        // Other tests run beside this one; none uploads pool bytes as narrow
        // from this thread, so the pool's narrow tally moved by none of ours.
        let _ = (narrow_p, narrow_p2);
        // The thread's source is back to `other` after the scope.
        assert_eq!(SOURCE.with(Cell::get), UploadSource::Other as u8);
        give(locked, bytes);
        give(plain, bytes);
    }

    /// The executor's buffers' arena is one, whatever thread asks: a buffer
    /// freed on one thread is the next thread's (its very extent).
    #[test]
    fn the_exec_logs_arena_is_one_for_every_thread_and_reuses_a_freed_buffer() {
        let arenas = on();
        let bytes = 40 << 20;
        let first = std::thread::spawn(move || {
            let ptr = {
                let _scope = scope_in(PoolClass::ExecLogs, bytes);
                take(bytes)
            };
            let at = ptr as usize;
            give(ptr, bytes);
            at
        })
        .join()
        .expect("a thread");
        let (again, arena) = std::thread::spawn(move || {
            let ptr = {
                let _scope = scope_in(PoolClass::ExecLogs, bytes);
                take(bytes)
            };
            let arena = arena_of(ptr);
            let at = ptr as usize;
            give(ptr, bytes);
            (at, arena)
        })
        .join()
        .expect("another thread");
        assert_eq!(arena, arenas.logs, "the logs' own arena");
        assert!(!arenas.ids.contains(&arena), "not a shared one");
        // The same extent, not more of the pool. (jemalloc moves a large
        // allocation's start by a random offset inside the extent's first page.)
        assert_eq!(again / PAGE, first / PAGE, "the freed buffer, taken again");
    }

    /// Many threads taking scoped allocations at once (as the executor's
    /// thread takes its window buffers while the producers take theirs): each
    /// gets extents of the pool of its own, none overlapping another's, each
    /// holding what its thread wrote; the pool's free ranges are under a lock,
    /// each arena jemalloc's own locks.
    #[test]
    fn scoped_allocations_from_many_threads_at_once_never_share_the_pools_bytes() {
        let _ = on();
        let bytes = 3 << 20;
        let per = 6usize;
        let threads = 2 * ARENAS;
        let barrier = std::sync::Barrier::new(threads);
        let got: Vec<Vec<(usize, usize)>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let barrier = &barrier;
                    s.spawn(move || {
                        barrier.wait();
                        let mut mine = Vec::new();
                        for k in 0..per {
                            let ptr = {
                                let _scope = scope(bytes);
                                take(bytes)
                            };
                            assert!(is_pinned(ptr.cast(), bytes), "thread {t} allocation {k}");
                            // SAFETY: `bytes` bytes of a live allocation.
                            unsafe {
                                std::ptr::write_bytes(ptr.cast::<u8>(), (t * per + k) as u8, bytes)
                            };
                            mine.push((ptr as usize, t * per + k));
                        }
                        barrier.wait();
                        for &(at, tag) in &mine {
                            // SAFETY: as written above, freed below.
                            let all = unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
                            assert!(all.iter().all(|&b| b == tag as u8), "thread {t}'s bytes");
                        }
                        mine
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a thread"))
                .collect()
        });
        let mut spans: Vec<usize> = got.iter().flatten().map(|&(at, _)| at).collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0] + bytes <= w[1], "two allocations overlap");
        }
        assert_eq!(spans.len(), threads * per);
        for &(at, _) in got.iter().flatten() {
            give(at as *mut c_void, bytes);
        }
    }
}
