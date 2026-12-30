//! Return free allocator pages to the OS at named boundaries with `LAMBDA_VM_ALLOC_PURGE`.
//! Jemalloc's disabled decay keeps freed pages resident, and another phase may not reuse the same
//! arenas or size classes. [`purge_point`] uses the binary's installed [`AllocatorHooks`] to
//! release them and [`stats`] uses the same hooks for memory reporting.
//!
//! Auto mode normally purges at phase A and base completion only after [`note_memory_pressure`].
//! After [`note_no_disk`], check actual headroom with [`has_room`] because the spill forecast can
//! overstate resident use.

/// Shared NUL-terminated jemalloc options for the allocator configuration export. Disable decay and
/// enable Linux transparent huge pages for extents and metadata. Use the same value in the CLI and
/// prover test harness so both run with the same allocator settings.
#[cfg(target_os = "linux")]
pub const NEVER_PURGE_CONF: &[u8] =
    b"dirty_decay_ms:-1,muzzy_decay_ms:-1,thp:always,metadata_thp:always\0";
/// [`NEVER_PURGE_CONF`] off Linux: no transparent huge pages, the two decay
/// words alone.
#[cfg(not(target_os = "linux"))]
pub const NEVER_PURGE_CONF: &[u8] = b"dirty_decay_ms:-1,muzzy_decay_ms:-1\0";

/// The allocator's statistics, in bytes (jemalloc's `stats.*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocStats {
    /// Live: what the program asked for and has not freed.
    pub allocated: usize,
    /// In active pages.
    pub active: usize,
    /// Held in pages: live, freed-and-dirty, and metadata (an upper bound: a
    /// fresh extent counts before it is touched).
    pub resident: usize,
    pub mapped: usize,
    pub retained: usize,
}

/// The binary's allocator, as the lib may ask it: its statistics, and a purge
/// of every arena's dirty pages (`true` when it ran).
#[derive(Clone, Copy, Debug)]
pub struct AllocatorHooks {
    pub stats: fn() -> Option<AllocStats>,
    pub purge_all: fn() -> bool,
}

static HOOKS: std::sync::OnceLock<AllocatorHooks> = std::sync::OnceLock::new();

/// The binary installs its allocator's hooks, once, at startup. Returns `false`
/// when hooks were already installed (the first stay).
pub fn install(hooks: AllocatorHooks) -> bool {
    HOOKS.set(hooks).is_ok()
}

/// The installed hooks, else the lib's own test build's jemalloc.
fn hooks() -> Option<AllocatorHooks> {
    HOOKS.get().copied().or(BUILT_IN)
}

/// The lib's test build installs jemalloc as its global allocator (`lib.rs`).
#[cfg(test)]
const BUILT_IN: Option<AllocatorHooks> = Some(AllocatorHooks {
    stats: jemalloc_stats,
    purge_all: jemalloc_purge_all,
});

/// Outside the lib's tests the binary owns the allocator: nothing built in.
#[cfg(not(test))]
const BUILT_IN: Option<AllocatorHooks> = None;

/// The allocator's statistics, when the binary's hooks (or the lib's test
/// build) can read them.
pub fn stats() -> Option<AllocStats> {
    // The page-locked pool's arenas count in jemalloc's resident bytes what
    // they hold free, which is room for the block's later allocations: off,
    // as the host's readings take the pool's free part off. A decision on a
    // purge reads [`kept_bytes`] instead.
    hooks().and_then(|h| (h.stats)()).map(|mut s| {
        s.resident = s
            .resident
            .saturating_sub(multilinear::pinned::arena_free_bytes() as usize);
        s
    })
}

/// What one purge did.
#[derive(Clone, Copy, Debug)]
pub struct Purge {
    /// The purge's own wall time.
    pub secs: f64,
    /// jemalloc's resident bytes before and after (live, dirty and metadata).
    pub resident_before: usize,
    pub resident_after: usize,
}

/// `LAMBDA_VM_ALLOC_PURGE`: `auto` (and unset or empty) purges at
/// [`AUTO_POINTS`] once memory is short ([`note_memory_pressure`]), a no-disk
/// block with room excepted ([`ROOM_ENV`]); `off`
/// purges nowhere; `all`, or a list of the boundary names [`purge_point`] is
/// called with, separated by commas or dots (`base.tree`, for job specs that
/// split their knobs on commas), purges there regardless. The block's points:
/// `phase-a` (phase A done, `block.rs`), `base` (the base proved) and `tree`
/// (the top proved, before the block verifier), the last two in the
/// whole-block harness.
pub const ALLOC_PURGE_ENV: &str = "LAMBDA_VM_ALLOC_PURGE";

/// The points `auto` purges at under memory pressure. `tree` is not one: it
/// trims the block verifier's start, not the proof's peak.
const AUTO_POINTS: [&str; 2] = ["phase-a", "base"];

/// Whether the block in progress found its memory short.
static PRESSURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The block's memory is short (its spill's queue budgets armed): `auto`
/// purges at its next points.
pub fn note_memory_pressure() {
    PRESSURE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// A new block starts: no pressure seen yet, and no word on its disk.
pub fn clear_memory_pressure() {
    PRESSURE.store(false, std::sync::atomic::Ordering::Relaxed);
    note_no_disk(None);
}

/// What `auto` weighs at its points in a block that proves with no disk (with
/// live regeneration, which drops what it can rebuild): the
/// line past which the block's memory is short (the block's pressure share of
/// its host target) and what the block may still add past a boundary (its
/// regeneration window's ceiling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoDisk {
    pub line: u64,
    pub headroom: u64,
}

/// The block in progress proves with no disk, when it does.
static NO_DISK: std::sync::Mutex<Option<NoDisk>> = std::sync::Mutex::new(None);

/// The block says whether it proves with no disk (`Some`), once it knows:
/// `auto` then purges at its points only without room ([`has_room`]). `None`,
/// a block without live regeneration, purges there whenever memory is short.
pub fn note_no_disk(no_disk: Option<NoDisk>) {
    *NO_DISK.lock().unwrap_or_else(|e| e.into_inner()) = no_disk;
}

/// `LAMBDA_VM_ALLOC_PURGE_ROOM`: `auto` (unset or empty, the default) lets a
/// no-disk block with room skip `auto`'s purges ([`has_room`]); `off` purges
/// at them whenever memory is short, as a block without live regeneration
/// does.
pub const ROOM_ENV: &str = "LAMBDA_VM_ALLOC_PURGE_ROOM";

/// What [`ROOM_ENV`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomSetting {
    Auto,
    Off,
}

/// A value of [`ROOM_ENV`]; nonsense is an error.
pub fn parse_room(value: Option<&str>) -> Result<RoomSetting, String> {
    match value.map(str::trim) {
        None | Some("" | "auto") => Ok(RoomSetting::Auto),
        Some("off") => Ok(RoomSetting::Off),
        Some(v) => Err(format!("{ROOM_ENV} must be auto or off, got `{v}`")),
    }
}

/// Whether a no-disk block has room at a boundary: its resident set and its
/// headroom together stay under its line. A block without live regeneration
/// has none to weigh, and neither has one whose resident set cannot be read: both purge.
///
/// The p90 block, VmRSS at phase A's end and at the base's end (ZEN5 096): on a
/// 118 GiB host 66.8 and 68.2 GiB against a line of 92.0, room at both; on a
/// 64 GiB host 36.1 and 45.6 GiB (the median 33.1 and 33.2) against 45.9, room
/// at neither. Without the purge at phase A's end that host admitted 4 leaf
/// programs beside the base where it admitted 24, and proved 2.2 s slower
/// (the tree budget's resident reading, the default then).
pub(crate) fn has_room(no_disk: Option<NoDisk>, resident: Option<u64>) -> bool {
    match (no_disk, resident) {
        (Some(no_disk), Some(resident)) => resident.saturating_add(no_disk.headroom) < no_disk.line,
        _ => false,
    }
}

/// What the knob says at a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Purge,
    /// `auto` at one of its points, with no memory pressure.
    Skip,
    /// `auto` at one of its points, under memory pressure, in a no-disk block
    /// with room.
    Room,
    /// Not a point the knob purges at.
    No,
}

fn decide(setting: Option<&str>, point: &str, pressure: bool, room: bool) -> Decision {
    match setting.map(str::trim) {
        None | Some("") | Some("auto") if AUTO_POINTS.contains(&point) => {
            if !pressure {
                Decision::Skip
            } else if room {
                Decision::Room
            } else {
                Decision::Purge
            }
        }
        None | Some("") | Some("auto") | Some("off") => Decision::No,
        Some(setting) if names_point(setting, point) => Decision::Purge,
        Some(_) => Decision::No,
    }
}

/// Whether `point` is one of the boundaries `setting` names.
fn names_point(setting: &str, point: &str) -> bool {
    setting
        .split([',', '.'])
        .map(str::trim)
        .any(|p| p == "all" || p == point)
}

/// At the boundary `point`, purge every jemalloc arena's dirty pages when
/// [`ALLOC_PURGE_ENV`] says so ([`decide`]), and print one `ALLOC PURGE` line
/// (the wall time and jemalloc's resident bytes before and after, or why
/// `auto` skipped it). Returns what it did, or `None` when it did not purge or
/// the build cannot.
pub fn purge_point(point: &str) -> Option<Purge> {
    let setting = std::env::var(ALLOC_PURGE_ENV).ok();
    let pressure = PRESSURE.load(std::sync::atomic::Ordering::Relaxed);
    let no_disk = match parse_room(std::env::var(ROOM_ENV).ok().as_deref()) {
        Ok(RoomSetting::Auto) => *NO_DISK.lock().unwrap_or_else(|e| e.into_inner()),
        Ok(RoomSetting::Off) => None,
        Err(why) => {
            eprintln!("ALLOC PURGE {point}: {why}; the room is not weighed");
            None
        }
    };
    let resident = resident_bytes();
    let room = has_room(no_disk, resident);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    match decide(setting.as_deref(), point, pressure, room) {
        Decision::No => return None,
        Decision::Skip => {
            eprintln!("ALLOC PURGE {point}: skipped (auto, no memory pressure)");
            return None;
        }
        Decision::Room => {
            if let (Some(no_disk), Some(resident)) = (no_disk, resident) {
                eprintln!(
                    "ALLOC PURGE {point}: skipped (auto, no disk, the host has room; VmRSS {:.2} + \
                     {:.2} of the line {:.2} GiB)",
                    gib(resident),
                    gib(no_disk.headroom),
                    gib(no_disk.line)
                );
            }
            return None;
        }
        Decision::Purge => {}
    }
    let purge = purge_all_arenas()?;
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "ALLOC PURGE {point}: {:.3}s · jemalloc resident {:.2} → {:.2} GiB",
        purge.secs,
        gib(purge.resident_before),
        gib(purge.resident_after)
    );
    Some(purge)
}

/// `LAMBDA_VM_ALLOC_WATERMARK`: a monitor beside the whole block that purges
/// every arena when the block's memory is short ([`note_memory_pressure`]),
/// the process's resident set has reached [`WATERMARK_SHARE`] of the host
/// target, and the allocator holds at least [`WATERMARK_MIN_PURGEABLE`] a
/// purge can return ([`purgeable`]), at most once per [`WATERMARK_SPACING`]
/// after a fire that returned [`WATERMARK_MIN_RETURNED`] and once per
/// [`WATERMARK_RETRY`] after one that returned less ([`watermark_spacing`]).
/// `auto` (unset or empty, the default) runs it; `off` does not. It reaches the
/// pages a phase frees and does not reuse *inside* the phase, which no
/// boundary point can: at the p90 block on a 48 GiB emulated host the binding
/// peaks were phase A's end and level 1's end, both retention made after the
/// last purge point (BIG 683, I-MEMFIT §5.1–§6). A host with room never
/// reaches the share, so it never fires there. Each fire prints one
/// `ALLOC WATERMARK fire` line; [`Watermark::finish`] prints the count.
pub const WATERMARK_ENV: &str = "LAMBDA_VM_ALLOC_WATERMARK";

/// The watermark: this share of the host target. The p90 block's recursion
/// reaches ≈ 94 GiB against a 110.7 GiB target on a 128 GiB host (85 %), so
/// it stays off there.
pub const WATERMARK_SHARE: f64 = 0.9;

/// The least purgeable bytes ([`purgeable`]) worth a purge.
pub const WATERMARK_MIN_PURGEABLE: u64 = 4 << 30;

/// How often the monitor reads the host.
const WATERMARK_TICK: std::time::Duration = std::time::Duration::from_millis(500);

/// The least time between a fire that returned [`WATERMARK_MIN_RETURNED`] and
/// the next.
pub const WATERMARK_SPACING: std::time::Duration = std::time::Duration::from_secs(5);

/// A fire that returned at least this starts the full [`WATERMARK_SPACING`].
pub const WATERMARK_MIN_RETURNED: u64 = 1 << 30;

/// The least time between a fire that returned less than
/// [`WATERMARK_MIN_RETURNED`] and the next: it does not hold the next fire
/// back for the full spacing, but the monitor cannot spin purges that find
/// little, each of which takes every arena's lock.
pub const WATERMARK_RETRY: std::time::Duration = std::time::Duration::from_secs(1);

/// The highest-VmRSS reading the watermark monitor took since the window was
/// last read ([`peak_window`]): VmRSS, jemalloc's allocated, active and
/// resident bytes, and the seconds since the monitor started.
#[derive(Clone, Copy, Debug, Default)]
struct PeakSample {
    rss: u64,
    allocated: u64,
    active: u64,
    resident: u64,
    at: f64,
}

static PEAK: std::sync::Mutex<Option<PeakSample>> = std::sync::Mutex::new(None);

/// The window's highest-VmRSS reading in words, and a new window; `None`
/// without a running monitor (or before its first reading). A phase's
/// `ALLOC PEAK` line: its live heap (allocated) against what the allocator holds
/// (resident) at its highest VmRSS, read every [`WATERMARK_TICK`], and of
/// that, what a purge could return (resident − active, [`purgeable`]).
pub fn peak_window() -> Option<String> {
    let sample = PEAK.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Some(format!(
        "VmRSS {:.2} GiB at {:.1}s · jemalloc allocated {:.2} · resident {:.2} (resident − allocated {:.2}) · \
         active {:.2} (purgeable {:.2})",
        gib(sample.rss),
        sample.at,
        gib(sample.allocated),
        gib(sample.resident),
        gib(sample.resident.saturating_sub(sample.allocated)),
        gib(sample.active),
        gib(sample.resident.saturating_sub(sample.active))
    ))
}

/// What [`WATERMARK_ENV`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatermarkSetting {
    Auto,
    Off,
}

/// A value of [`WATERMARK_ENV`]; nonsense is an error.
pub fn parse_watermark(value: Option<&str>) -> Result<WatermarkSetting, String> {
    match value.map(str::trim) {
        None | Some("" | "auto") => Ok(WatermarkSetting::Auto),
        Some("off") => Ok(WatermarkSetting::Off),
        Some(v) => Err(format!("{WATERMARK_ENV} must be auto or off, got `{v}`")),
    }
}

/// What a purge can return: jemalloc's resident bytes less its active ones,
/// that is its dirty pages (and metadata). The gap to `allocated` also counts
/// the free space inside active pages, which a purge cannot return: at the
/// median on a 32 GiB emulated host a fire read that gap at ≥ 4 GiB and
/// returned nothing (VmRSS 25.52 → 25.50 GiB), and its spacing held the next
/// fire past level 1's peak (RYZEN 058b, I-MEMFIT §6.13).
pub(crate) fn purgeable(stats: &AllocStats) -> u64 {
    stats.resident.saturating_sub(stats.active) as u64
}

/// The freed pages the process keeps and a purge could return: every
/// [`purgeable`] page of the allocator's own figures but the page-locked
/// pool's. Free pages the pool's arenas took past the pool count. While buffers
/// past it are live this reads high, by at most what they hold resident and at
/// most the arenas' free pages a purge cannot return (the pool's, and untouched
/// ones past it); by all of those where the system does not say which pages are
/// resident. That costs at most a purge. Once a one-machine prove retires the
/// pool's netting, the pool's free pages count as well.
pub(crate) fn kept_bytes() -> Option<u64> {
    use multilinear::pinned::{stats_epoch, unreturnable_free_bytes};
    let all = || Some(purgeable(&(hooks()?.stats)()?));
    kept_from(stats_epoch, all, unreturnable_free_bytes)
}

/// `all`, which refreshes the allocator's statistics once, less `pool`, which
/// reads them as they are. Another thread's refresh in between would set the
/// two against different moments, and the figure could read low: then once
/// more, and after that `all` whole.
fn kept_from(
    mut epoch: impl FnMut() -> Option<u64>,
    all: impl Fn() -> Option<u64>,
    pool: impl Fn() -> u64,
) -> Option<u64> {
    for _ in 0..2 {
        let Some(before) = epoch() else { break };
        let kept = all()?.saturating_sub(pool());
        if epoch() == Some(before + 1) {
            return Some(kept);
        }
    }
    all()
}

/// What a purge returned: jemalloc's resident bytes before less after
/// (nothing when they grew while it ran).
fn returned(purge: &Purge) -> u64 {
    purge.resident_before.saturating_sub(purge.resident_after) as u64
}

/// The least time after a fire that `returned` these bytes before the next:
/// [`WATERMARK_SPACING`] from [`WATERMARK_MIN_RETURNED`] up, else
/// [`WATERMARK_RETRY`].
fn watermark_spacing(returned: u64) -> std::time::Duration {
    if returned >= WATERMARK_MIN_RETURNED {
        WATERMARK_SPACING
    } else {
        WATERMARK_RETRY
    }
}

/// Whether the watermark fires now: memory pressure, the resident set at or
/// over the share of `target`, enough purgeable bytes, and the spacing since
/// the last fire (`last`: the time since it and the bytes it returned). No
/// reading: no fire.
fn watermark_fires(
    pressure: bool,
    resident: Option<u64>,
    purgeable: Option<u64>,
    target: u64,
    last: Option<(std::time::Duration, u64)>,
) -> bool {
    pressure
        && resident.is_some_and(|r| r as f64 >= WATERMARK_SHARE * target as f64)
        && purgeable.is_some_and(|p| p >= WATERMARK_MIN_PURGEABLE)
        && last.is_none_or(|(since, returned)| since >= watermark_spacing(returned))
}

/// The running watermark monitor ([`start_watermark`]); stopped and joined by
/// [`Watermark::finish`] or when dropped.
pub struct Watermark {
    stop: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    handle: Option<std::thread::JoinHandle<(usize, f64)>>,
    target: u64,
    purges: bool,
}

/// Starts the watermark monitor against the host `target` (bytes), unless the
/// build cannot read the allocator. Under [`WATERMARK_ENV`] `off` (or
/// nonsense, which it prints) it only samples, for the `ALLOC PEAK` lines
/// ([`peak_window`]), and never purges.
pub fn start_watermark(target: u64) -> Option<Watermark> {
    let purges = match parse_watermark(std::env::var(WATERMARK_ENV).ok().as_deref()) {
        Ok(WatermarkSetting::Auto) => true,
        Ok(WatermarkSetting::Off) => false,
        Err(why) => {
            eprintln!("ALLOC WATERMARK: {why}; sampling only");
            false
        }
    };
    let hooks = hooks()?;
    *PEAK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let stop = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let flag = stop.clone();
    let handle = std::thread::Builder::new()
        .name("alloc-watermark".to_string())
        .spawn(move || watch(hooks, target, purges, &flag))
        .ok()?;
    Some(Watermark {
        stop,
        handle: Some(handle),
        target,
        purges,
    })
}

/// The monitor's loop: a reading every [`WATERMARK_TICK`] until stopped.
/// Returns the fires and their summed seconds.
fn watch(
    hooks: AllocatorHooks,
    target: u64,
    purges: bool,
    stop: &(std::sync::Mutex<bool>, std::sync::Condvar),
) -> (usize, f64) {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let t0 = std::time::Instant::now();
    // The last fire: when, and the bytes it returned.
    let (mut fires, mut secs, mut last) = (0usize, 0.0f64, None::<(std::time::Instant, u64)>);
    let mut stopped = stop.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        stopped = stop
            .1
            .wait_timeout(stopped, WATERMARK_TICK)
            .unwrap_or_else(|e| e.into_inner())
            .0;
        if *stopped {
            return (fires, secs);
        }
        let resident = resident_bytes();
        let stats = (hooks.stats)();
        if let (Some(rss), Some(st)) = (resident, stats) {
            let mut peak = PEAK.lock().unwrap_or_else(|e| e.into_inner());
            if peak.is_none_or(|p| rss > p.rss) {
                *peak = Some(PeakSample {
                    rss,
                    allocated: st.allocated as u64,
                    active: st.active as u64,
                    resident: st.resident as u64,
                    at: t0.elapsed().as_secs_f64(),
                });
            }
        }
        let pressure = PRESSURE.load(std::sync::atomic::Ordering::Relaxed);
        if !purges || !pressure {
            continue;
        }
        let can = stats.as_ref().map(purgeable);
        let since = last.map(|(at, r)| (at.elapsed(), r));
        if !watermark_fires(pressure, resident, can, target, since) {
            continue;
        }
        let Some(purge) = purge_with(hooks) else {
            continue;
        };
        let after = resident_bytes();
        let back = returned(&purge);
        fires += 1;
        secs += purge.secs;
        last = Some((std::time::Instant::now(), back));
        eprintln!(
            "ALLOC WATERMARK fire #{fires} at {:.1}s: VmRSS {:.2} → {} GiB · jemalloc resident {:.2} \
             → {:.2} GiB · {:.3}s · purgeable {:.2} GiB, returned {:.2} · next ≥ {}s",
            t0.elapsed().as_secs_f64(),
            gib(resident.unwrap_or(0)),
            after.map_or("unread".to_string(), |a| format!("{:.2}", gib(a))),
            gib(purge.resident_before as u64),
            gib(purge.resident_after as u64),
            purge.secs,
            gib(can.unwrap_or(0)),
            gib(back),
            watermark_spacing(back).as_secs()
        );
    }
}

impl Watermark {
    fn stop(&mut self) -> Option<(usize, f64)> {
        *self.stop.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.stop.1.notify_all();
        self.handle.take().and_then(|h| h.join().ok())
    }

    /// Stops the monitor and says what it did: the `ALLOC WATERMARK end` line.
    pub fn finish(mut self) -> String {
        let (fires, secs) = self.stop().unwrap_or((0, 0.0));
        if !self.purges {
            return "ALLOC WATERMARK end: off (sampling only), 0 fire(s)".to_string();
        }
        format!(
            "ALLOC WATERMARK end: {fires} fire(s), Σ {secs:.2}s (auto: memory pressure, VmRSS ≥ \
             {WATERMARK_SHARE:.2} × {:.2} GiB, ≥ {} GiB purgeable, ≥ {}s after a fire that returned \
             ≥ {} GiB, else ≥ {}s)",
            self.target as f64 / (1u64 << 30) as f64,
            WATERMARK_MIN_PURGEABLE >> 30,
            WATERMARK_SPACING.as_secs(),
            WATERMARK_MIN_RETURNED >> 30,
            WATERMARK_RETRY.as_secs()
        )
    }
}

impl Drop for Watermark {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// Purge every arena now, whatever [`ALLOC_PURGE_ENV`] says: for a caller
/// that has just freed memory it must see leave the process (a block's
/// partial drops). `None` when the build cannot purge.
pub fn purge_now() -> Option<Purge> {
    purge_all_arenas()
}

/// A job of this many guest cycles or more keeps no freed pages: 2^27. The
/// first progress reading past it purges once ([`note_job_cycles`]), and the
/// job's boundaries purge as before.
pub(crate) const KEEP_CYCLES_MAX: u64 = 1 << 27;

/// Whether a resident prover keeps its freed pages at a boundary of its jobs
/// instead of purging them: the job is under [`KEEP_CYCLES_MAX`] cycles
/// (`cycles`, the most it has seen so far; 0 before a job's first reading), the
/// host's headroom is at least a quarter of the memory target, and the pages
/// it keeps (`kept`: freed but resident) are at most [`kept_cap`]. Kept pages
/// spare the next job its page faults (0.17 s a block on one card, 0.36 s on a
/// one-host pair; a boundary keeps about 3-6 GiB on today's blocks). No
/// target, or no reading of the headroom or the pages: purge. The error is the
/// reason to purge.
pub(crate) fn keep_pages(
    cycles: u64,
    headroom: Option<u64>,
    kept: Option<u64>,
    target: u64,
) -> Result<(), &'static str> {
    if target == u64::MAX {
        return Err("no memory target");
    }
    if cycles >= KEEP_CYCLES_MAX {
        return Err("a job of 2^27 cycles or more");
    }
    if headroom.is_none_or(|headroom| headroom < target / 4) {
        return Err("headroom under a quarter of the target");
    }
    match kept {
        None => Err("no reading"),
        Some(kept) if kept > kept_cap(target) => Err("over the cap"),
        Some(_) => Ok(()),
    }
}

/// [`keep_pages`] on the pages the process keeps now ([`kept_bytes`]), with a
/// line that says the decision and how close they came to the cap. Whether a
/// purge then ran is its caller's to say.
pub(crate) fn keeps_now(cycles: u64, headroom: Option<u64>, target: u64) -> bool {
    let kept = kept_bytes();
    let keeps = keep_pages(cycles, headroom, kept, target);
    eprintln!(
        "ALLOC KEEP: freed bytes {}, at most {}: {}",
        kept.map_or("unavailable".to_string(), |kept| kept.to_string()),
        kept_cap(target),
        keeps.map_or_else(
            |why| format!("request purge ({why})"),
            |()| "keep".to_string()
        )
    );
    keeps.is_ok()
}

/// The most freed pages a boundary keeps: 18 GiB, or a sixth of the memory
/// target on a smaller host (a coordinator's job end frees 10-17 GiB on
/// today's blocks). Pages one process keeps are invisible to another
/// process's own readings: a pair's worker leaves this cap out of its
/// BLAKE2B admission's target ([`crate::block_whir::admission_target_bytes`])
/// and, on a host with no cgroup reading, out of its memory target.
pub(crate) fn kept_cap(target: u64) -> u64 {
    KEPT_CAP_MAX.min(target / 6)
}

/// [`kept_cap`] on a large host: 18 GiB.
const KEPT_CAP_MAX: u64 = 18 << 30;

/// The most guest cycles the job in progress has seen (its count pass, its
/// walk); 0 once a job is done ([`job_done`]).
static JOB_CYCLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The one gate of the purges that return kept pages: a boundary's and a
/// crossing's never run at once.
static KEPT_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gated_purge() -> Option<Purge> {
    let _gate = KEPT_GATE.lock().unwrap_or_else(|e| e.into_inner());
    purge_now()
}

/// Whether a progress reading moved the job from under [`KEEP_CYCLES_MAX`]
/// (`before`, the most seen until then) to at or past it (`now`): true once
/// per job, whatever the order of the readings.
fn crosses(before: u64, now: u64) -> bool {
    before < KEEP_CYCLES_MAX && now >= KEEP_CYCLES_MAX
}

/// Records a progress reading in `seen` (the most so far) and says whether it
/// is the job's first past [`KEEP_CYCLES_MAX`].
fn first_crossing(seen: &std::sync::atomic::AtomicU64, cycles: u64) -> bool {
    crosses(
        seen.fetch_max(cycles, std::sync::atomic::Ordering::AcqRel),
        cycles,
    )
}

/// A progress reading of the job in progress: the guest cycles its count pass
/// or its walk has seen. The first past [`KEEP_CYCLES_MAX`] returns the pages
/// the last boundary kept, on a thread of its own beside the job. Decisions
/// taken before that purge ends read the kept pages too (a few GiB, on a
/// block this large); that costs a rare block time, never a proof.
pub(crate) fn note_job_cycles(cycles: u64) {
    if first_crossing(&JOB_CYCLES, cycles) {
        let ticket = kept_purge_begins(&KEPT_PURGE);
        let crossing = move || {
            if let Some(purge) = settled_purge(&KEPT_PURGE, ticket, gated_purge) {
                eprintln!(
                    "ALLOC PURGE: job past {cycles} cycles, kept pages returned in {:.3}s · \
                     jemalloc resident {} to {} bytes",
                    purge.secs, purge.resident_before, purge.resident_after,
                );
            }
        };
        // No thread to be had: purge here, on the job's thread.
        if std::thread::Builder::new()
            .name("alloc-crossing-purge".into())
            .spawn(crossing)
            .is_err()
        {
            crossing();
        }
    }
}

/// What the purge that made the job large did with the pages the last
/// boundary kept, for the job in progress: a ticket naming that purge and its
/// state, in one word ([`kept_word`]). Only that purge's own success writes
/// [`KEPT_RETURNED`]; a purge that fails or unwinds writes [`KEPT_FAILED`],
/// and a job's end ([`job_done`], [`JobEnd`]) puts a fresh [`KEPT_UNKNOWN`].
/// A purge of an earlier job that ends late finds another ticket there and
/// writes nothing.
static KEPT_PURGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The next ticket of [`KEPT_PURGE`].
static KEPT_TICKETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// No purge has made this job large yet (or the job has just ended).
const KEPT_UNKNOWN: u64 = 0;
/// The job's purge of its kept pages is running.
const KEPT_IN_FLIGHT: u64 = 1;
/// The job's purge of its kept pages ran (or there were none to speak of).
const KEPT_RETURNED: u64 = 2;
/// The job's purge of its kept pages failed or unwound: they may still be held.
const KEPT_FAILED: u64 = 3;

/// A ticket and a state in one word.
fn kept_word(ticket: u64, state: u64) -> u64 {
    (ticket << 2) | state
}

/// The state of a [`kept_word`].
fn kept_state(word: u64) -> u64 {
    word & 3
}

/// A purge of the kept pages starts: a fresh ticket, in flight.
fn kept_purge_begins(slot: &std::sync::atomic::AtomicU64) -> u64 {
    let ticket = KEPT_TICKETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    slot.store(
        kept_word(ticket, KEPT_IN_FLIGHT),
        std::sync::atomic::Ordering::Release,
    );
    ticket
}

/// The purge of `ticket` ends: its result, unless the slot moved on.
fn kept_purge_ends(slot: &std::sync::atomic::AtomicU64, ticket: u64, returned: bool) {
    let state = if returned { KEPT_RETURNED } else { KEPT_FAILED };
    let _ = slot.compare_exchange(
        kept_word(ticket, KEPT_IN_FLIGHT),
        kept_word(ticket, state),
        std::sync::atomic::Ordering::AcqRel,
        std::sync::atomic::Ordering::Acquire,
    );
}

/// A job ends: nothing known of the next one's kept pages.
fn kept_purge_resets(slot: &std::sync::atomic::AtomicU64) {
    let ticket = KEPT_TICKETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    slot.store(
        kept_word(ticket, KEPT_UNKNOWN),
        std::sync::atomic::Ordering::Release,
    );
}

/// Settles a purge's ticket however the purge ends: a return with a purge
/// is [`KEPT_RETURNED`]; no purge, or an unwind, is [`KEPT_FAILED`]. So no
/// admission waits on a purge that will never finish, and none reads a failed
/// one as success.
struct KeptSettle<'a> {
    slot: &'a std::sync::atomic::AtomicU64,
    ticket: u64,
    returned: bool,
}

impl Drop for KeptSettle<'_> {
    fn drop(&mut self) {
        kept_purge_ends(self.slot, self.ticket, self.returned);
    }
}

/// Runs the purge of `ticket` and settles it at every exit ([`KeptSettle`]).
fn settled_purge(
    slot: &std::sync::atomic::AtomicU64,
    ticket: u64,
    purge: impl FnOnce() -> Option<Purge>,
) -> Option<Purge> {
    let mut settle = KeptSettle {
        slot,
        ticket,
        returned: false,
    };
    let purge = purge();
    settle.returned = purge.is_some();
    purge
}

/// How long an admission waits for a crossing's purge in flight: 2 s. Past
/// it the admission goes ahead and counts the allocator's freed pages as held
/// (a job-end purge takes under half a second on today's hosts) and says so.
const CROSSING_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Waits, through the gate, until the job's purge in `slot` is no longer in
/// flight or `limit` passes; how it ended ([`Wait`]). Only a purge that
/// returned the kept pages is [`Wait::Returned`]: one that failed or unwound,
/// none at all this job, or a wait past `limit` leaves the admission counting
/// the freed pages as held. The gate
/// is only tried, never waited on, so a purge that stalls holding it cannot
/// hold the admission past `limit`.
fn wait_for_crossing(
    slot: &std::sync::atomic::AtomicU64,
    gate: &std::sync::Mutex<()>,
    limit: std::time::Duration,
) -> Wait {
    use std::sync::TryLockError;
    let settled = || {
        let state = kept_state(slot.load(std::sync::atomic::Ordering::Acquire));
        (state != KEPT_IN_FLIGHT).then_some(state)
    };
    let start = std::time::Instant::now();
    loop {
        let state = match gate.try_lock() {
            Ok(_held) => settled(),
            Err(TryLockError::Poisoned(held)) => {
                let _held = held.into_inner();
                settled()
            }
            Err(TryLockError::WouldBlock) => None,
        };
        match state {
            Some(KEPT_RETURNED) => return Wait::Returned,
            Some(_) => return Wait::NotReturned,
            None if start.elapsed() >= limit => return Wait::TimedOut,
            None => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    }
}

/// How an admission's wait for the job's purge ended ([`wait_for_crossing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    /// The purge returned the kept pages.
    Returned,
    /// The purge failed or unwound, or none ran this job.
    NotReturned,
    /// The purge was still running at the limit.
    TimedOut,
}

/// The job is done: the next starts with no cycles seen and nothing known of
/// its kept pages.
pub(crate) fn job_done() {
    job_ends(&JOB_CYCLES, &KEPT_PURGE);
}

/// A job ends: no cycles seen in `cycles`, and `kept` reset under a fresh
/// ticket ([`job_done`], [`JobEnd`]).
fn job_ends(cycles: &std::sync::atomic::AtomicU64, kept: &std::sync::atomic::AtomicU64) {
    cycles.store(0, std::sync::atomic::Ordering::Release);
    kept_purge_resets(kept);
}

/// The most guest cycles the job in progress has seen, for a test.
#[cfg(test)]
pub(crate) fn job_cycles() -> u64 {
    JOB_CYCLES.load(std::sync::atomic::Ordering::Acquire)
}

/// Sets what the job in progress has seen, for a test (no purge).
#[cfg(test)]
pub(crate) fn set_job_cycles(cycles: u64) {
    JOB_CYCLES.store(cycles, std::sync::atomic::Ordering::Release);
}

/// Ends the job however it leaves (a proof, an error, an unwind): the next
/// job's first large reading purges again.
#[must_use]
pub(crate) struct JobEnd<'a>(
    &'a std::sync::atomic::AtomicU64,
    &'a std::sync::atomic::AtomicU64,
);

impl JobEnd<'static> {
    /// The job in progress.
    pub(crate) fn job() -> Self {
        JobEnd(&JOB_CYCLES, &KEPT_PURGE)
    }
}

impl Drop for JobEnd<'_> {
    fn drop(&mut self) {
        job_ends(self.0, self.1);
    }
}

/// A memory-heavy admission (the BLAKE2B round tables' share) is about to read
/// what the process holds: it must see no kept pages, since guest cycles do
/// not bound that memory. The job counts as large from here (its boundaries
/// purge): if no cycle reading crossed yet, this call purges, through the same
/// gate and on this thread; else it waits until the crossing's purge is done.
/// Whether the kept pages are back (or there were none to speak of): when
/// not (the wait timed out, the purge failed), the admission counts the
/// allocator's freed pages as held, not as room
/// ([`crate::block_whir::held_bytes_after`]).
pub(crate) fn purge_kept_before_admission() -> bool {
    let crossed = first_crossing(&JOB_CYCLES, KEEP_CYCLES_MAX);
    let step = admission_step(crossed, kept_bytes());
    kept_returned_for_admission(step, &KEPT_PURGE, &KEPT_GATE, CROSSING_WAIT, gated_purge)
}

/// [`purge_kept_before_admission`] after its step: `slot` holds what the
/// job's purge of its kept pages did, `purge` is the purge this call runs
/// when it made the job large. True only when the kept pages are back (or
/// there were none to speak of); a purge that fails or unwinds, here or on
/// the crossing's thread, leaves `slot` saying so, and this call, and every
/// later admission of the job, returns false.
fn kept_returned_for_admission(
    step: AdmissionStep,
    slot: &std::sync::atomic::AtomicU64,
    gate: &std::sync::Mutex<()>,
    limit: std::time::Duration,
    purge: impl FnOnce() -> Option<Purge>,
) -> bool {
    match step {
        AdmissionStep::Go { settles } => {
            if settles {
                // This call made the job large and read nothing kept to
                // speak of: a later admission of the job has nothing to wait
                // for. Without a reading nothing is recorded, and a later
                // admission that finds pages kept counts them as held.
                let ticket = kept_purge_begins(slot);
                kept_purge_ends(slot, ticket, true);
            }
            true
        }
        AdmissionStep::Purge => {
            let ticket = kept_purge_begins(slot);
            match settled_purge(slot, ticket, purge) {
                Some(purge) => {
                    eprintln!(
                        "ALLOC PURGE: kept pages returned before an admission in {:.3}s · \
                         jemalloc resident {} to {} bytes",
                        purge.secs, purge.resident_before, purge.resident_after,
                    );
                    true
                }
                None => {
                    eprintln!(
                        "ALLOC PURGE: no purge before an admission: freed pages count as held"
                    );
                    false
                }
            }
        }
        AdmissionStep::Wait => match wait_for_crossing(slot, gate, limit) {
            Wait::Returned => true,
            Wait::NotReturned => {
                eprintln!(
                    "ALLOC PURGE: the job's purge of its kept pages did not return them: freed \
                     pages count as held"
                );
                false
            }
            Wait::TimedOut => {
                eprintln!(
                    "ALLOC PURGE: an admission went ahead after {}s without the crossing's \
                     purge: freed pages count as held",
                    limit.as_secs()
                );
                false
            }
        },
    }
}

/// What an admission does about kept pages ([`purge_kept_before_admission`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdmissionStep {
    /// Nothing kept to speak of (or no allocator reading): no purge, no wait.
    /// `settles` when this call made the job large and the allocator read
    /// under [`KEPT_NOTHING`]: the job's kept pages are recorded as returned.
    Go { settles: bool },
    /// This call made the job large: it purges, on its own thread.
    Purge,
    /// A cycle crossing made the job large first: wait for its purge.
    Wait,
}

/// The admission's step: `crossed` when this call made the job large,
/// `kept` the allocator's freed pages now ([`kept_bytes`]).
fn admission_step(crossed: bool, kept: Option<u64>) -> AdmissionStep {
    match kept {
        Some(bytes) if bytes >= KEPT_NOTHING => {
            if crossed {
                AdmissionStep::Purge
            } else {
                AdmissionStep::Wait
            }
        }
        Some(_) => AdmissionStep::Go { settles: crossed },
        None => AdmissionStep::Go { settles: false },
    }
}

/// Freed pages under this (1 GiB) count as nothing kept for an admission: its
/// reading errs by less, inside the memory target's reserve.
const KEPT_NOTHING: u64 = 1 << 30;

/// Purge at a boundary of a resident prover's jobs unless the block noted
/// memory pressure or [`keep_pages`] keeps them
/// ([`crate::block_whir::retain_room`]).
pub(crate) fn purge_unless_retained() -> Option<Purge> {
    if retained() {
        return None;
    }
    gated_purge()
}

/// A one-machine job's outcome, a failed one's freed pages returned first: the
/// job stopped before the boundaries that purge, and nothing it freed is of use
/// to the next one, which would start on top of them.
pub(crate) fn purge_failed_job<T, E>(outcome: Result<T, E>) -> Result<T, E> {
    purge_if_failed(outcome, gated_purge)
}

fn purge_if_failed<T, E>(
    outcome: Result<T, E>,
    purge: impl FnOnce() -> Option<Purge>,
) -> Result<T, E> {
    if outcome.is_err()
        && let Some(purge) = purge()
    {
        eprintln!(
            "ALLOC PURGE: failed job, kept pages returned in {:.3}s · jemalloc resident {} to {} bytes",
            purge.secs, purge.resident_before, purge.resident_after,
        );
    }
    outcome
}

#[test]
fn only_a_failed_job_returns_its_pages_at_once() {
    let calls = std::cell::Cell::new(0);
    let purge = || {
        calls.set(calls.get() + 1);
        None
    };
    assert_eq!(purge_if_failed(Ok::<_, ()>(7), purge), Ok(7));
    assert_eq!(calls.get(), 0);
    assert_eq!(
        purge_if_failed(Err::<(), _>("refused"), purge),
        Err("refused")
    );
    assert_eq!(calls.get(), 1);
}

/// Whether this boundary keeps its freed pages: no memory pressure noted and
/// [`keep_pages`] keeps them.
fn retained() -> bool {
    let cycles = JOB_CYCLES.load(std::sync::atomic::Ordering::Acquire);
    if PRESSURE.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("ALLOC KEEP: request purge (memory pressure)");
        return false;
    }
    crate::block_whir::retain_room(cycles)
}

/// Whether a resident job's end keeps its freed pages: only a job asked to
/// (`retain`: the coordinator's proved job) and only when `room` says so. A
/// pair's worker and a failed job always purge.
fn job_end_keeps(retain: bool, room: impl FnOnce() -> bool) -> bool {
    retain && room()
}

/// Reclaim the host allocations of a finished resident job, unless the
/// coordinator (`retain`) keeps them for the next one
/// ([`purge_unless_retained`]). A pair's worker always purges: it idles
/// between its jobs, and only the coordinator sees the next block's size. The
/// pinned pool keeps its pages (the purge asks the system to take back what its
/// arenas hold free past it), and purging leaves the CUDA context untouched.
pub(crate) fn purge_resident_job(retain: bool) {
    let purge = if job_end_keeps(retain, retained) {
        None
    } else {
        gated_purge()
    };
    job_done();
    if let Some(purge) = purge {
        eprintln!(
            "CLUSTER TCP: idle allocator purge {:.3}s · jemalloc resident {} to {} bytes",
            purge.secs, purge.resident_before, purge.resident_after,
        );
    }
}

/// Purge every arena through the hooks, timed, with the resident bytes
/// before and after.
fn purge_all_arenas() -> Option<Purge> {
    purge_with(hooks()?)
}

fn purge_with(hooks: AllocatorHooks) -> Option<Purge> {
    let resident = || (hooks.stats)().map(|s| s.resident);
    let resident_before = resident()?;
    let t = std::time::Instant::now();
    if !(hooks.purge_all)() {
        return None;
    }
    let secs = t.elapsed().as_secs_f64();
    Some(Purge {
        secs,
        resident_before,
        resident_after: resident()?,
    })
}

/// jemalloc's statistics, the epoch turned first (they are cached until it
/// turns).
#[cfg(test)]
fn jemalloc_stats() -> Option<AllocStats> {
    use tikv_jemalloc_ctl::{epoch, stats};
    epoch::advance().ok()?;
    Some(AllocStats {
        allocated: stats::allocated::read().ok()?,
        active: stats::active::read().ok()?,
        resident: stats::resident::read().ok()?,
        mapped: stats::mapped::read().ok()?,
        retained: stats::retained::read().ok()?,
    })
}

/// `arena.<MALLCTL_ARENAS_ALL>.purge` (4096, jemalloc's "every arena" index): a
/// control that neither reads nor writes, so every pointer is null.
#[cfg(test)]
fn jemalloc_purge_all() -> bool {
    // SAFETY: the name is NUL-terminated, and a control that takes no value is
    // called with null old and new pointers and zero lengths, as jemalloc's
    // `NEITHER_READ_NOR_WRITE` requires.
    let rc = unsafe {
        tikv_jemalloc_sys::mallctl(
            c"arena.4096.purge".as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        eprintln!("ALLOC PURGE: arena.4096.purge returned {rc}");
    }
    rc == 0
}

/// This process's resident bytes, the page-locked pool's unused part taken
/// off ([`raw_resident_bytes`]).
pub fn resident_bytes() -> Option<u64> {
    // The page-locked pool's unused part is resident from its lock on, but it
    // is the room the block's later allocations take: counted once, as they
    // are taken.
    Some(raw_resident_bytes()?.saturating_sub(multilinear::pinned::unused_pool_bytes()))
}

/// This process's resident bytes (`VmRSS`), on Linux, the page-locked pool
/// whole: what the host really holds, for a decision on memory the pool will
/// not serve.
pub(crate) fn raw_resident_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib: u64 = status
        .lines()
        .find(|l| l.starts_with("VmRSS:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(kib << 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The boundary's rule: a small job on a host with room keeps; a large
    /// job, a host short of headroom (or unread), too many kept pages, or no
    /// target purges.
    #[test]
    fn keep_pages_keeps_only_small_jobs_with_room() {
        const G: u64 = 1 << 30;
        let target = 110 * G;
        let m = |cycles: u64| cycles * 1_000_000;
        let cases = [
            // cycles, headroom, kept, keeps
            (m(80), Some(40 * G), 6 * G, true),
            (0, Some(40 * G), 6 * G, true),
            (KEEP_CYCLES_MAX - 1, Some(40 * G), 6 * G, true),
            (KEEP_CYCLES_MAX, Some(40 * G), 6 * G, false),
            (m(1_000), Some(40 * G), 6 * G, false),
            (m(80), Some(target / 4), 6 * G, true),
            (m(80), Some(target / 4 - 1), 6 * G, false),
            (m(80), None, 6 * G, false),
            (m(80), Some(40 * G), 18 * G, true),
            (m(80), Some(40 * G), 18 * G + 1, false),
            (m(80), Some(40 * G), 100 * G, false),
        ];
        for (cycles, headroom, kept, keeps) in cases {
            assert_eq!(
                keep_pages(cycles, headroom, Some(kept), target).is_ok(),
                keeps,
                "{cycles} cycles, headroom {headroom:?}, kept {kept}"
            );
        }
        let no_target = keep_pages(0, Some(u64::MAX), Some(0), u64::MAX);
        assert_eq!(no_target, Err("no memory target"));
        let unread = keep_pages(0, Some(40 * G), None, target);
        assert_eq!(unread, Err("no reading"));
        // A small host keeps a sixth of its target.
        assert_eq!(kept_cap(48 * G), 8 * G);
        assert_eq!(kept_cap(110 * G), 18 * G);
        assert!(keep_pages(0, Some(24 * G), Some(8 * G), 48 * G).is_ok());
        let over = keep_pages(0, Some(24 * G), Some(8 * G + 1), 48 * G);
        assert_eq!(over, Err("over the cap"));
    }

    /// The pool's pages come off only a figure of the same refresh: with
    /// another thread's refresh in between the reading is taken again, and
    /// after a second one nothing comes off.
    #[test]
    fn the_pools_pages_come_off_a_figure_of_the_same_refresh_only() {
        let read = |epochs: &[Option<u64>]| {
            let mut epochs = epochs.iter().copied();
            let kept = kept_from(|| epochs.next().expect("a reading"), || Some(10), || 4);
            assert_eq!(epochs.next(), None, "every epoch read");
            kept
        };
        assert_eq!(read(&[Some(1), Some(2)]), Some(6));
        assert_eq!(read(&[Some(1), Some(3), Some(3), Some(4)]), Some(6));
        assert_eq!(read(&[Some(1), Some(3), Some(3), Some(5)]), Some(10));
        assert_eq!(read(&[None]), Some(10));
        assert_eq!(kept_from(|| Some(1), || None, || 4), None);
    }

    /// An admission purges only when freed pages are there to return: the
    /// call that made the job large purges, a later one waits for the
    /// crossing's purge, and under 1 GiB it goes on at once. A block's
    /// BLAKE2B rounds from 2^20 ask.
    #[test]
    fn an_admission_purges_kept_pages_only_when_there_are_some() {
        const G: u64 = 1 << 30;
        assert_eq!(admission_step(true, Some(4 * G)), AdmissionStep::Purge);
        assert_eq!(admission_step(false, Some(4 * G)), AdmissionStep::Wait);
        assert_eq!(
            admission_step(true, Some(KEPT_NOTHING)),
            AdmissionStep::Purge
        );
        assert_eq!(
            admission_step(true, Some(KEPT_NOTHING - 1)),
            AdmissionStep::Go { settles: true }
        );
        assert_eq!(
            admission_step(false, Some(0)),
            AdmissionStep::Go { settles: false }
        );
        assert_eq!(
            admission_step(true, None),
            AdmissionStep::Go { settles: false },
            "no reading is no word on the kept pages"
        );
        use crate::tables::blake2b::{KEPT_PAGES_ROUNDS, purges_kept_pages};
        assert!(!purges_kept_pages(KEPT_PAGES_ROUNDS - 1));
        assert!(purges_kept_pages(KEPT_PAGES_ROUNDS));
        assert!(purges_kept_pages(60_000_000), "the 88 GiB block");
    }

    /// A job's end keeps pages only on the coordinator's proved job with room:
    /// the worker (`retain` false) and a failed job purge whatever the room.
    #[test]
    fn only_a_proved_coordinator_job_keeps_pages_at_its_end() {
        assert!(job_end_keeps(true, || true));
        assert!(!job_end_keeps(true, || false));
        assert!(!job_end_keeps(false, || true));
        assert!(!job_end_keeps(false, || panic!(
            "the worker never reads the room"
        )));
    }

    /// A crossing's purge that panics still settles its ticket, and an
    /// admission waiting on a purge that never settles goes ahead at its
    /// limit, counting the freed pages as held.
    #[test]
    fn a_crossing_purge_that_dies_never_blocks_an_admission() {
        use std::sync::atomic::AtomicU64;
        let slot = AtomicU64::new(0);
        let ticket = kept_purge_begins(&slot);
        let died = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            settled_purge(&slot, ticket, || panic!("the purge died"))
        }));
        assert!(died.is_err());
        let gate = std::sync::Mutex::new(());
        assert_eq!(
            wait_for_crossing(&slot, &gate, std::time::Duration::ZERO),
            Wait::NotReturned
        );
        let stuck = AtomicU64::new(0);
        kept_purge_begins(&stuck);
        let limit = std::time::Duration::from_millis(20);
        let start = std::time::Instant::now();
        assert_eq!(
            wait_for_crossing(&stuck, &gate, limit),
            Wait::TimedOut,
            "it went ahead"
        );
        assert!(start.elapsed() >= limit);
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        // A purge that stalls holding the gate: the wait still ends at its
        // limit, even with the purge already settled.
        let done = AtomicU64::new(0);
        let ticket = kept_purge_begins(&done);
        kept_purge_ends(&done, ticket, true);
        let held = gate.lock().unwrap();
        let start = std::time::Instant::now();
        assert_eq!(
            wait_for_crossing(&done, &gate, limit),
            Wait::TimedOut,
            "it went ahead"
        );
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        drop(held);
        assert_eq!(wait_for_crossing(&done, &gate, limit), Wait::Returned);
    }

    /// The pages a resident job holds when its kept pages may still be there:
    /// 60 GiB resident, 21 GiB of them freed-and-dirty (the memory target
    /// tests' reading). An admission that has them back charges 39 GiB, one
    /// that does not charges all 60.
    fn admission_charge(kept_returned: bool) -> u64 {
        const GIB: usize = 1 << 30;
        let stats = Some(AllocStats {
            resident: 30 * GIB,
            active: 9 * GIB,
            ..AllocStats::default()
        });
        crate::block_whir::held_for(Some(60 * GIB), stats, kept_returned)
    }

    /// A purge that ran and returned the pages.
    fn a_purge_that_returned() -> Option<Purge> {
        Some(Purge {
            secs: 0.0,
            resident_before: 30 << 30,
            resident_after: 9 << 30,
        })
    }

    /// An admission that waits on the crossing's purge charges the full
    /// resident set when that purge failed, by an error return or a panic:
    /// only a purge that returned the pages takes them off. The purge that
    /// made the job large, run by the admission itself, too.
    #[test]
    fn an_admission_after_a_failed_kept_purge_charges_the_full_resident_set() {
        use std::sync::atomic::AtomicU64;
        const GIB: u64 = 1 << 30;
        let gate = std::sync::Mutex::new(());
        let limit = std::time::Duration::from_secs(1);
        let unreached = || -> Option<Purge> { panic!("a waiting admission never purges") };
        // The crossing's thread: an error return, then a panic.
        let failed = AtomicU64::new(0);
        let ticket = kept_purge_begins(&failed);
        assert!(settled_purge(&failed, ticket, || None).is_none());
        let returned_back =
            kept_returned_for_admission(AdmissionStep::Wait, &failed, &gate, limit, unreached);
        assert!(!returned_back, "an error return is no purge");
        assert_eq!(admission_charge(returned_back), 60 * GIB);
        let died = AtomicU64::new(0);
        let ticket = kept_purge_begins(&died);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            settled_purge(&died, ticket, || panic!("the purge died"))
        }));
        assert!(unwound.is_err());
        let returned_back =
            kept_returned_for_admission(AdmissionStep::Wait, &died, &gate, limit, unreached);
        assert!(!returned_back, "a panic is no purge");
        assert_eq!(admission_charge(returned_back), 60 * GIB);
        // The admission that made the job large purges itself: an error
        // return charges in full, there and at every later admission of the
        // job; a panic leaves the slot failed for the job's later admissions.
        let own = AtomicU64::new(0);
        assert!(!kept_returned_for_admission(
            AdmissionStep::Purge,
            &own,
            &gate,
            limit,
            || None
        ));
        assert!(!kept_returned_for_admission(
            AdmissionStep::Wait,
            &own,
            &gate,
            limit,
            unreached
        ));
        let own_died = AtomicU64::new(0);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kept_returned_for_admission(AdmissionStep::Purge, &own_died, &gate, limit, || {
                panic!("the purge died")
            })
        }));
        assert!(unwound.is_err());
        assert!(!kept_returned_for_admission(
            AdmissionStep::Wait,
            &own_died,
            &gate,
            limit,
            unreached
        ));
        // No purge of the kept pages this job at all: nothing says they are
        // back.
        let none = AtomicU64::new(0);
        kept_purge_resets(&none);
        assert!(!kept_returned_for_admission(
            AdmissionStep::Wait,
            &none,
            &gate,
            limit,
            unreached
        ));
    }

    /// A purge that returns the pages keeps #1107's admission: the wait for
    /// the crossing's purge, the admission's own purge and an admission with
    /// nothing kept all take the freed pages off the resident set, and a
    /// later admission of the same job does too.
    #[test]
    fn an_admission_after_a_kept_purge_that_returned_them_is_unchanged() {
        use std::sync::atomic::AtomicU64;
        const GIB: u64 = 1 << 30;
        let gate = std::sync::Mutex::new(());
        // Far past the crossing thread's 20 ms: a loaded runner cannot time
        // the wait out.
        let limit = std::time::Duration::from_secs(10);
        let unreached = || -> Option<Purge> { panic!("a waiting admission never purges") };
        // The crossing's purge, on its own thread, while the admission waits.
        let slot: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let ticket = kept_purge_begins(slot);
        let crossing = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            settled_purge(slot, ticket, a_purge_that_returned)
        });
        let returned_back =
            kept_returned_for_admission(AdmissionStep::Wait, slot, &gate, limit, unreached);
        assert!(crossing.join().unwrap().is_some());
        assert!(returned_back);
        assert_eq!(admission_charge(returned_back), 39 * GIB);
        // The admission's own purge, then a later admission of the job.
        let own = AtomicU64::new(0);
        assert!(kept_returned_for_admission(
            AdmissionStep::Purge,
            &own,
            &gate,
            limit,
            a_purge_that_returned
        ));
        assert!(kept_returned_for_admission(
            AdmissionStep::Wait,
            &own,
            &gate,
            limit,
            unreached
        ));
        // Nothing kept to speak of: no purge, and the job's later admission
        // has nothing to wait for.
        let nothing = AtomicU64::new(0);
        assert!(kept_returned_for_admission(
            AdmissionStep::Go { settles: true },
            &nothing,
            &gate,
            limit,
            unreached
        ));
        assert!(kept_returned_for_admission(
            AdmissionStep::Wait,
            &nothing,
            &gate,
            limit,
            unreached
        ));
        assert!(kept_returned_for_admission(
            AdmissionStep::Go { settles: false },
            &AtomicU64::new(0),
            &gate,
            limit,
            unreached
        ));
    }

    /// The admission that made the job large without an allocator reading
    /// records nothing: a later admission of the job that finds pages kept
    /// counts them as held. With a reading under 1 GiB it records them
    /// returned, as before.
    #[test]
    fn an_admission_without_a_reading_records_no_returned_pages() {
        use std::sync::atomic::{AtomicU64, Ordering};
        const GIB: u64 = 1 << 30;
        let gate = std::sync::Mutex::new(());
        let limit = std::time::Duration::from_secs(1);
        let unreached = || -> Option<Purge> { panic!("this admission never purges") };
        let blind = AtomicU64::new(0);
        kept_purge_resets(&blind);
        assert!(kept_returned_for_admission(
            admission_step(true, None),
            &blind,
            &gate,
            limit,
            unreached
        ));
        assert_eq!(kept_state(blind.load(Ordering::Acquire)), KEPT_UNKNOWN);
        let later = kept_returned_for_admission(
            admission_step(false, Some(4 * GIB)),
            &blind,
            &gate,
            limit,
            unreached,
        );
        assert!(!later, "no purge ran: the kept pages count as held");
        assert_eq!(admission_charge(later), 60 * GIB);
        let read = AtomicU64::new(0);
        assert!(kept_returned_for_admission(
            admission_step(true, Some(KEPT_NOTHING - 1)),
            &read,
            &gate,
            limit,
            unreached
        ));
        assert_eq!(kept_state(read.load(Ordering::Acquire)), KEPT_RETURNED);
    }

    /// A job's end ([`job_done`], [`JobEnd`]) forgets the cycles it saw and
    /// what its purge did, under a fresh ticket: a purge of the ended job
    /// that settles after it writes nothing, and the next job's admission
    /// that waits finds nothing returned.
    #[test]
    fn a_jobs_end_resets_its_cycles_and_its_purge() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let cycles = AtomicU64::new(0);
        let kept = AtomicU64::new(0);
        for settled in [Some(true), Some(false), None] {
            assert!(first_crossing(&cycles, KEEP_CYCLES_MAX));
            let ticket = kept_purge_begins(&kept);
            if let Some(returned) = settled {
                kept_purge_ends(&kept, ticket, returned);
            }
            job_ends(&cycles, &kept);
            assert_eq!(cycles.load(Ordering::Acquire), 0);
            assert_eq!(kept_state(kept.load(Ordering::Acquire)), KEPT_UNKNOWN);
            kept_purge_ends(&kept, ticket, true);
            assert_eq!(
                kept_state(kept.load(Ordering::Acquire)),
                KEPT_UNKNOWN,
                "the ended job's purge writes nothing"
            );
            assert_eq!(
                wait_for_crossing(&kept, &std::sync::Mutex::new(()), std::time::Duration::ZERO),
                Wait::NotReturned
            );
        }
    }

    /// A purge of an earlier job that settles late writes nothing over the
    /// next job's: the job's end moved the ticket on.
    #[test]
    fn a_late_purge_of_an_earlier_job_settles_nothing() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let slot = AtomicU64::new(0);
        let earlier = kept_purge_begins(&slot);
        kept_purge_resets(&slot);
        kept_purge_ends(&slot, earlier, true);
        assert_eq!(kept_state(slot.load(Ordering::Acquire)), KEPT_UNKNOWN);
        let now = kept_purge_begins(&slot);
        kept_purge_ends(&slot, earlier, true);
        assert_eq!(kept_state(slot.load(Ordering::Acquire)), KEPT_IN_FLIGHT);
        kept_purge_ends(&slot, now, false);
        assert_eq!(kept_state(slot.load(Ordering::Acquire)), KEPT_FAILED);
    }

    /// A job that fails still ends: its guard resets what it saw and what its
    /// purge did, so the next job's first large reading fires again and its
    /// admissions read nothing of this job's purge.
    #[test]
    fn a_failed_job_leaves_the_gate_reset() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let seen = AtomicU64::new(0);
        let kept = AtomicU64::new(0);
        let job = |seen: &AtomicU64, kept: &AtomicU64| -> Result<(), String> {
            let _end = JobEnd(seen, kept);
            assert!(first_crossing(seen, 2 * KEEP_CYCLES_MAX));
            let ticket = kept_purge_begins(kept);
            kept_purge_ends(kept, ticket, true);
            let proved: Result<(), String> = Err("the block did not prove".into());
            proved?;
            Ok(())
        };
        assert!(job(&seen, &kept).is_err());
        assert_eq!(seen.load(Ordering::Acquire), 0);
        assert_eq!(kept_state(kept.load(Ordering::Acquire)), KEPT_UNKNOWN);
        assert!(first_crossing(&seen, KEEP_CYCLES_MAX), "the next job fires");
    }

    /// A job's first reading at or past the line purges once, whatever the
    /// order of its readings (the count pass and the walk race); the next job
    /// starts again.
    #[test]
    fn the_first_crossing_of_a_job_purges_once() {
        use std::sync::atomic::AtomicU64;
        let seen = AtomicU64::new(0);
        let line = KEEP_CYCLES_MAX;
        let fired: Vec<bool> = [line / 2, line - 1, line + 5, line, 2 * line, line / 3]
            .into_iter()
            .map(|c| first_crossing(&seen, c))
            .collect();
        assert_eq!(fired, [false, false, true, false, false, false]);
        // A job that never reaches the line never fires.
        let small = AtomicU64::new(0);
        assert!(
            ![1, line - 1, 7]
                .into_iter()
                .any(|c| first_crossing(&small, c))
        );
        // job_done's reset: the next large job fires again.
        seen.store(0, std::sync::atomic::Ordering::Release);
        assert!(first_crossing(&seen, line));
    }

    /// Runs the ignored test `name` alone in a process of its own, with no
    /// allocator options from outside.
    fn runs_alone(name: &str) {
        let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["--exact", name, "--ignored", "--nocapture"])
            .env_remove("_RJEM_MALLOC_CONF")
            .env_remove("MALLOC_CONF")
            .env("ALLOC_OPTIONS_CHILD", "1")
            .output()
            .expect("the test binary runs");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{name}:\n{stdout}\n{stderr}"
        );
    }

    /// Free pages the pool's arenas took past the pool count as kept, whatever
    /// live buffers of the pool hold: they alone take a boundary over its cap
    /// and an admission to its purge.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    fn free_overflow_past_the_pool_counts_as_kept() {
        runs_alone(
            "alloc_purge::tests::free_overflow_past_the_pool_counts_as_kept_in_a_process_of_its_own",
        );
    }

    /// Run by [`free_overflow_past_the_pool_counts_as_kept`]: the pool, locked
    /// by a stand-in, stays for the process's life.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    #[ignore = "run in a process of its own by free_overflow_past_the_pool_counts_as_kept"]
    fn free_overflow_past_the_pool_counts_as_kept_in_a_process_of_its_own() {
        use multilinear::pinned::{is_pinned, with_pinned};
        assert!(
            std::env::var_os("ALLOC_OPTIONS_CHILD").is_some(),
            "run by its parent"
        );
        const MIB: usize = 1 << 20;
        math_cuda::pinned::set_lock(|_, _| true);
        assert_eq!(math_cuda::pinned::set_pool_gib_for_tests(3), 3);
        math_cuda::pinned::lock_pool().expect("the pool");
        let buffer = |bytes: usize, written: usize| {
            let mut list = Vec::with_capacity(bytes);
            list.resize(written, 1u8);
            list
        };
        // In the pool: 40 buffers just over 32 MiB, each given 40, so a fifth
        // of what they hold is rounding. Past it (more than a piece, so the
        // pool never serves it): 1.25 GiB, 576 MiB of it written.
        let mut pooled: Vec<Vec<u8>> = (0..40)
            .map(|_| with_pinned(32 * MIB + 1, || buffer(32 * MIB + 1, 0)))
            .collect();
        assert!(pooled.iter().all(|b| is_pinned(b.as_ptr(), 32 * MIB + 1)));
        let past = with_pinned(1280 * MIB, || buffer(1280 * MIB, 576 * MIB));
        assert!(!is_pinned(past.as_ptr(), 576 * MIB));
        // Freed: the overflow, 4 of the pool's buffers, and 512 MiB of the
        // ordinary arenas.
        drop(past);
        pooled.truncate(36);
        drop(buffer(512 * MIB, 512 * MIB));

        let returnable = ((512 + 576) * MIB) as u64;
        // The allocator's metadata grows with the host's CPU threads.
        let slack = 128 * MIB as u64;
        let kept = kept_bytes().expect("the allocator's figures");
        assert!(
            (returnable..returnable + slack).contains(&kept),
            "the ordinary pages and the overflow, not the pool's: {kept}"
        );
        // Neither part alone is over the cap, or over an admission's 1 GiB.
        let target = 6 * (kept - slack);
        let ordinary = Some(576 * MIB as u64 + slack);
        assert!(keep_pages(0, Some(target), ordinary, target).is_ok());
        assert!(!keeps_now(0, Some(target), target), "the boundary purges");
        assert!(purge_kept_before_admission());
        let left = kept_bytes().expect("the allocator's figures");
        assert!(left < slack, "the admission purged: {left}");
        assert!(keeps_now(0, Some(target), target), "nothing left to return");
        drop(pooled);
    }

    /// ★ The lib's test harness runs the CLI's compiled allocator options
    /// ([`NEVER_PURGE_CONF`], exported beside `TEST_ALLOC` in `lib.rs`): in a
    /// child process whose environment has no `_RJEM_MALLOC_CONF` (which
    /// would set the same options from outside, so a read-back could not tell
    /// them apart), jemalloc reads back both decay timers off and, on Linux,
    /// transparent huge pages for its extents and its metadata.
    #[test]
    fn the_lib_tests_run_the_clis_allocator_options() {
        runs_alone("alloc_purge::tests::the_lib_tests_allocator_options_in_a_process_of_its_own");
    }

    /// Run by [`the_lib_tests_run_the_clis_allocator_options`].
    #[test]
    #[ignore = "run in a process of its own by the_lib_tests_run_the_clis_allocator_options"]
    fn the_lib_tests_allocator_options_in_a_process_of_its_own() {
        assert!(
            std::env::var_os("ALLOC_OPTIONS_CHILD").is_some(),
            "run by its parent"
        );
        assert!(
            std::env::var_os("_RJEM_MALLOC_CONF").is_none(),
            "the parent removes _RJEM_MALLOC_CONF"
        );
        // SAFETY: both names are NUL-terminated `ssize_t` options.
        let decay: (isize, isize) = unsafe {
            (
                tikv_jemalloc_ctl::raw::read(b"opt.dirty_decay_ms\0").expect("readable"),
                tikv_jemalloc_ctl::raw::read(b"opt.muzzy_decay_ms\0").expect("readable"),
            )
        };
        assert_eq!(
            decay,
            (-1, -1),
            "opt.dirty_decay_ms and opt.muzzy_decay_ms (jemalloc's defaults are 10000 and 0): \
             the lib's `_rjem_malloc_conf` export is missing or was not read"
        );
        #[cfg(target_os = "linux")]
        {
            let read = |name: &[u8]| -> String {
                // SAFETY: the name is NUL-terminated and the option is a
                // `const char *` jemalloc keeps for the process's life.
                let ptr: *const std::ffi::c_char =
                    unsafe { tikv_jemalloc_ctl::raw::read(name) }.expect("readable");
                assert!(!ptr.is_null(), "the option is set");
                // SAFETY: a non-null option string is NUL-terminated.
                unsafe { std::ffi::CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            assert_eq!(read(b"opt.thp\0"), "always", "opt.thp");
            assert_eq!(read(b"opt.metadata_thp\0"), "always", "opt.metadata_thp");
        }
    }

    /// The knob names its boundaries: `all`, or a list split on commas or dots,
    /// spaces allowed.
    #[test]
    fn the_purge_knob_names_its_boundaries() {
        assert!(names_point("all", "base"));
        assert!(names_point("base,tree", "tree"));
        assert!(names_point("base.tree", "base"));
        assert!(names_point("phase-a.base", "phase-a"));
        assert!(names_point(" base , tree ", "base"));
        assert!(!names_point("base,tree", "phase-a"));
        assert!(!names_point("", "base"));
    }

    #[test]
    fn the_watermark_knob_reads_auto_or_off() {
        assert_eq!(parse_watermark(None), Ok(WatermarkSetting::Auto));
        assert_eq!(parse_watermark(Some(" auto ")), Ok(WatermarkSetting::Auto));
        assert_eq!(parse_watermark(Some("off")), Ok(WatermarkSetting::Off));
        assert!(parse_watermark(Some("on")).is_err());
    }

    /// The watermark fires only under memory pressure, with the host at the
    /// share of its target, enough purgeable bytes and the spacing kept.
    #[test]
    fn the_watermark_fires_only_under_pressure_on_a_full_host() {
        const G: u64 = 1 << 30;
        let target = 100 * G;
        let s = std::time::Duration::from_secs;
        assert!(watermark_fires(
            true,
            Some(90 * G),
            Some(4 * G),
            target,
            None
        ));
        assert!(watermark_fires(
            true,
            Some(99 * G),
            Some(9 * G),
            target,
            Some((s(5), 2 * G))
        ));
        assert!(
            !watermark_fires(false, Some(99 * G), Some(9 * G), target, None),
            "no pressure"
        );
        assert!(
            !watermark_fires(true, Some(89 * G), Some(9 * G), target, None),
            "the host has room"
        );
        assert!(
            !watermark_fires(true, Some(99 * G), Some(3 * G), target, None),
            "too little purgeable"
        );
        assert!(
            !watermark_fires(true, None, Some(9 * G), target, None),
            "no reading"
        );
        assert!(
            !watermark_fires(true, Some(99 * G), None, target, None),
            "no stats"
        );
    }

    /// The trigger reads what a purge can return, resident − active, not the
    /// gap to allocated, which also counts free space inside active pages
    /// (RYZEN 058b: a fire on that gap returned nothing).
    #[test]
    fn the_watermark_reads_purgeable_bytes_not_the_gap_to_allocated() {
        const G: usize = 1 << 30;
        let fragmented = AllocStats {
            allocated: 20 * G,
            active: 26 * G,
            resident: 27 * G,
            ..AllocStats::default()
        };
        assert_eq!(purgeable(&fragmented), G as u64);
        assert!(
            !watermark_fires(
                true,
                Some(30 << 30),
                Some(purgeable(&fragmented)),
                22 << 30,
                None
            ),
            "7 GiB over allocated, but 1 GiB purgeable: no fire"
        );
        let dirty = AllocStats {
            active: 22 * G,
            ..fragmented
        };
        assert_eq!(purgeable(&dirty), 5 * G as u64);
        assert!(watermark_fires(
            true,
            Some(30 << 30),
            Some(purgeable(&dirty)),
            22 << 30,
            None
        ));
        let grown = Purge {
            secs: 0.7,
            resident_before: 26 * G,
            resident_after: 27 * G,
        };
        assert_eq!(returned(&grown), 0, "resident grew while it ran");
    }

    /// A fire that returned at least a GiB holds the next for the full
    /// spacing.
    #[test]
    fn a_fire_that_returned_a_gib_holds_the_next_for_the_spacing() {
        const G: u64 = 1 << 30;
        let ms = std::time::Duration::from_millis;
        let fires = |since, back| {
            watermark_fires(
                true,
                Some(99 * G),
                Some(9 * G),
                100 * G,
                Some((since, back)),
            )
        };
        assert_eq!(watermark_spacing(WATERMARK_MIN_RETURNED), WATERMARK_SPACING);
        assert!(!fires(ms(1000), G), "1 s after a fire that returned 1 GiB");
        assert!(
            !fires(ms(4900), 3 * G),
            "4.9 s after one that returned 3 GiB"
        );
        assert!(fires(ms(5000), 3 * G));
    }

    /// A fire that returned nothing cannot fire again within a second: purges
    /// that find little do not spin, each taking every arena's lock.
    #[test]
    fn a_fire_that_returned_nothing_cannot_fire_again_within_a_second() {
        const G: u64 = 1 << 30;
        let ms = std::time::Duration::from_millis;
        let fires = |since, back| {
            watermark_fires(
                true,
                Some(99 * G),
                Some(9 * G),
                100 * G,
                Some((since, back)),
            )
        };
        assert!(WATERMARK_RETRY >= std::time::Duration::from_secs(1));
        for since in [0, 1, 500, 999] {
            assert!(
                !fires(ms(since), 0),
                "{since} ms after a fire that returned nothing"
            );
        }
    }

    /// A started monitor samples (a peak window to read), stops, and reports
    /// its fires.
    #[test]
    fn the_watermark_monitor_starts_and_stops() {
        if std::env::var_os(WATERMARK_ENV).is_some() {
            return;
        }
        let w = start_watermark(u64::MAX).expect("the test build reads its jemalloc");
        std::thread::sleep(WATERMARK_TICK * 3);
        // The window needs a VmRSS reading (Linux's /proc); elsewhere it stays empty.
        if resident_bytes().is_some() {
            let peak = peak_window().expect("a reading after three ticks");
            assert!(peak.contains("jemalloc allocated"), "{peak}");
        }
        let line = w.finish();
        assert!(line.starts_with("ALLOC WATERMARK end: 0 fire(s)"), "{line}");
    }

    #[test]
    fn auto_purges_only_under_memory_pressure() {
        for setting in [None, Some(""), Some("auto"), Some(" auto ")] {
            for point in ["phase-a", "base"] {
                assert_eq!(
                    decide(setting, point, true, false),
                    Decision::Purge,
                    "{setting:?} {point}"
                );
                assert_eq!(
                    decide(setting, point, false, false),
                    Decision::Skip,
                    "{setting:?} {point}"
                );
            }
            assert_eq!(decide(setting, "tree", true, false), Decision::No);
        }
        for point in ["phase-a", "base", "tree"] {
            assert_eq!(decide(Some("off"), point, true, false), Decision::No);
            assert_eq!(decide(Some("all"), point, false, false), Decision::Purge);
        }
        assert_eq!(
            decide(Some("base.tree"), "tree", false, false),
            Decision::Purge
        );
        assert_eq!(
            decide(Some("base.tree"), "phase-a", true, false),
            Decision::No
        );
    }

    /// Room changes `auto` under memory pressure at its two points and nothing
    /// else: without pressure it skips as before, `tree` is no point of its,
    /// `off` purges nowhere, and a point the knob names is purged whatever the
    /// room.
    #[test]
    fn room_spares_only_autos_purges_under_pressure() {
        for setting in [None, Some(""), Some("auto"), Some(" auto ")] {
            for point in ["phase-a", "base"] {
                assert_eq!(
                    decide(setting, point, true, true),
                    Decision::Room,
                    "{setting:?} {point}"
                );
                assert_eq!(
                    decide(setting, point, false, true),
                    Decision::Skip,
                    "{setting:?} {point}"
                );
            }
            assert_eq!(decide(setting, "tree", true, true), Decision::No);
        }
        for point in ["phase-a", "base", "tree"] {
            assert_eq!(decide(Some("off"), point, true, true), Decision::No);
            assert_eq!(decide(Some("all"), point, true, true), Decision::Purge);
        }
        assert_eq!(
            decide(Some("phase-a.base"), "phase-a", true, true),
            Decision::Purge
        );
        assert_eq!(decide(Some("base"), "phase-a", true, true), Decision::No);
    }

    #[test]
    fn the_room_knob_reads_auto_or_off() {
        assert_eq!(parse_room(None), Ok(RoomSetting::Auto));
        assert_eq!(parse_room(Some("")), Ok(RoomSetting::Auto));
        assert_eq!(parse_room(Some(" auto ")), Ok(RoomSetting::Auto));
        assert_eq!(parse_room(Some("off")), Ok(RoomSetting::Off));
        assert!(parse_room(Some("on")).is_err());
    }

    /// GiB as bytes, to the hundredth the logs print.
    fn gib(x: f64) -> u64 {
        (x * (1u64 << 30) as f64) as u64
    }

    /// The p90 block's two boundaries as ZEN5 096 read them. On a 118 GiB host
    /// (line 92.03 GiB) the block has room at both and skips both purges; on a
    /// 64 GiB host (line 45.90 GiB) it has room at neither, nor has the median,
    /// and purges as it did.
    #[test]
    fn a_host_with_room_skips_and_a_64_gib_host_purges() {
        let headroom = 16 << 30;
        let large = Some(NoDisk {
            line: gib(92.03),
            headroom,
        });
        for (resident, at) in [(66.75, "phase A's end"), (68.17, "the base's end")] {
            assert!(has_room(large, Some(gib(resident))), "118 GiB, {at}");
        }
        let small = Some(NoDisk {
            line: gib(45.90),
            headroom,
        });
        for (resident, at) in [
            (36.08, "p90, phase A's end"),
            (45.60, "p90, the base's end"),
            (33.13, "the median, phase A's end"),
            (33.16, "the median, the base's end"),
        ] {
            assert!(!has_room(small, Some(gib(resident))), "64 GiB, {at}");
        }
    }

    /// A resident set that cannot be read is no room: the purge runs, as it
    /// did before the room was weighed.
    #[test]
    fn no_resident_reading_is_no_room() {
        const G: u64 = 1 << 30;
        let no_disk = Some(NoDisk {
            line: 90 * G,
            headroom: 16 * G,
        });
        assert!(!has_room(no_disk, None));
    }

    /// A purge goes through the hooks it is given: it reads the resident bytes
    /// before and after, and a purge that did not run is no purge.
    #[test]
    fn a_purge_runs_through_its_hooks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static RESIDENT: AtomicUsize = AtomicUsize::new(900);
        fn stats() -> Option<AllocStats> {
            Some(AllocStats {
                resident: RESIDENT.load(Ordering::SeqCst),
                ..AllocStats::default()
            })
        }
        fn purged() -> bool {
            RESIDENT.store(100, Ordering::SeqCst);
            true
        }
        fn refused() -> bool {
            false
        }
        fn blind() -> Option<AllocStats> {
            None
        }
        let purge = purge_with(AllocatorHooks {
            stats,
            purge_all: purged,
        })
        .expect("the hooks purge");
        assert_eq!((purge.resident_before, purge.resident_after), (900, 100));
        let refused = AllocatorHooks {
            stats,
            purge_all: refused,
        };
        assert!(purge_with(refused).is_none());
        let blind = AllocatorHooks {
            stats: blind,
            purge_all: purged,
        };
        assert!(purge_with(blind).is_none(), "no reading, no purge line");
    }

    /// The lib's test build reads its own jemalloc with no hook installed.
    #[test]
    fn the_test_build_reads_its_jemalloc() {
        assert!(stats().is_some_and(|s| s.allocated > 0 && s.resident >= s.allocated));
    }

    /// A purge hands back the pages freed buffers left: 512 buffers of 1 MiB,
    /// touched and freed on this thread. Under the posture's never-purge
    /// allocator they stay resident until the purge, which returns at least
    /// half of them (laptop: 525 → 4 MiB in 4 ms). Under jemalloc's default decay
    /// they may be gone already, so the test asks for the posture.
    #[test]
    #[ignore = "run under the posture: _RJEM_MALLOC_CONF=dirty_decay_ms:-1,muzzy_decay_ms:-1"]
    fn a_purge_returns_freed_buffers_pages() {
        let resident = || {
            tikv_jemalloc_ctl::epoch::advance().expect("the epoch turns");
            tikv_jemalloc_ctl::stats::resident::read().expect("stats.resident reads")
        };
        let before = resident();
        let buffers: Vec<Vec<u8>> = (0..512).map(|_| vec![1u8; 1 << 20]).collect();
        drop(buffers);
        let retained = resident();
        assert!(
            retained >= before + (256 << 20),
            "the freed buffers were not retained ({} → {} MiB): run under the posture's allocator",
            before >> 20,
            retained >> 20
        );
        let purge = purge_all_arenas().expect("the test build purges");
        assert!(
            purge.resident_before >= purge.resident_after + (256 << 20),
            "resident {} → {} MiB: the purge returned less than half of 512 MiB freed",
            purge.resident_before >> 20,
            purge.resident_after >> 20
        );
        println!(
            "PURGE UNIT: {:.3}s · resident {} → {} MiB",
            purge.secs,
            purge.resident_before >> 20,
            purge.resident_after >> 20
        );
    }
}
