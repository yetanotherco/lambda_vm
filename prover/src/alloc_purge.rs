//! Returning the allocator's freed pages to the OS at a phase boundary
//! (`LAMBDA_VM_ALLOC_PURGE`; by default only where memory is short).
//!
//! The posture's jemalloc never purges (`dirty_decay_ms:-1`), and a phase
//! rarely reuses the pages the one before it freed: they sit in other threads'
//! arenas or in size classes the next phase does not ask for. So a block's RSS
//! ratchets phase by phase. At the spill-on median (BIG 584) the live peaks are
//! flat, ≈ 36 GiB in the base, the tree and the verifier (decay 0), while
//! VmRSS climbs 52.75 → 56.56 → 60.28 GiB. One
//! `arena.<MALLCTL_ARENAS_ALL>.purge` hands every arena's dirty pages back, so
//! the next phase starts near its live set. Decay 0 does the same continuously
//! at +54 s of base.
//!
//! [`purge_point`] is the call a pipeline makes at a named boundary. The lib
//! does not own the allocator, the binary does: it purges through the
//! [`AllocatorHooks`] the binary [`install`]s (the CLI installs jemalloc's), or,
//! in the lib's own test builds, through the jemalloc their `lib.rs` installs.
//! Anywhere else the call does nothing. The same hooks give the allocator's
//! statistics ([`stats`]) to the readers that need them: the block's memory
//! ledger and the tree's late leaf emission.
//!
//! By default (`auto`) a purge runs only once the block's memory is short: at
//! phase A's end and the base's end, after the spill's queue budgets armed
//! ([`note_memory_pressure`], `block.rs`). At the p90 block 25481021 those two
//! purges took the base's phase-B peak 119.79 → 116.60 GiB and level 0's start
//! ≈ 115 → 55.6 GiB, where without them level 0 was OOM-killed (BIG 120, 1215);
//! a block that fits never arms, so it pays nothing.
//!
//! A block that proves with no disk ([`note_no_disk`]) notes memory pressure
//! from a forecast of the disk path's growth, and then never grows that way:
//! on a 118 GiB host the p90 block stayed under 68 GiB and still paid both
//! purges, 4.1 s of their own time (2.4 s at phase A's end, 1.6 s at the
//! base's). There `auto` purges at its two points only when the
//! resident set has come within the block's headroom of its pressure line
//! ([`has_room`], `LAMBDA_VM_ALLOC_PURGE_ROOM`): a 64 GiB host purges at both
//! as before, a host with room at neither.
//!
//! Phase B's time does not follow the purge. It follows the leaf programs the
//! tree proves beside the base. Under the tree budget's resident reading a
//! block that skips the purges keeps fewer of them there, because that reading
//! counts the pages the allocator still holds: at p90 on that host 13 of 26
//! stay beside the base, phase B is 3.4 s shorter and the tree 2.7 s longer.
//! With all 26 beside the base and no purge, phase B is as long as it is with
//! the purges. The budget's default reading takes those pages off
//! ([`crate::lfm::program_budget::READING_DEFAULT`]).

/// ★ The jemalloc options every binary that proves compiles in, as the
/// `_rjem_malloc_conf` export's NUL-terminated value: never purge (both decay
/// timers off) and, on Linux, transparent huge pages for jemalloc's extents
/// and its metadata. One constant for every site that exports it: the CLI
/// (`bin/cli/src/main.rs`, which explains the words and their measurements),
/// the prover's own lib-test harness (`lib.rs`, beside `TEST_ALLOC`), and the
/// export's self-test (`tests/jemalloc_conf.rs`); so a timing run of the lib's
/// harness and of the CLI run one allocator posture.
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
    // they hold free, which no purge returns (their hooks refuse every one)
    // and which is room for the block's later allocations: off, as the host's
    // readings take the pool's free part off.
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
    let resident = crate::lfm::program_budget::resident_bytes();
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

/// `LAMBDA_VM_TREE_LEVEL_PURGE`: a purge after each level of the block tree.
/// `auto` (unset or empty, the default) purges after a level only when the
/// block's memory is short ([`note_memory_pressure`]) and the process's
/// resident set has reached [`LEVEL_PURGE_SHARE`] of the host target, so a
/// host with room never purges; `off` never purges there; `always` purges after
/// every level (a measurement arm). A tree level frees what it allocated —
/// its programs, its proofs' working sets — into pages the next level rarely
/// reuses: at the p90 block on a 74 GiB emulated host the recursion's VmRSS
/// peaked 12.9–30 GiB over its live heap (BIG 662, decay 0 against the
/// posture, I-MEMFIT §1.7b).
pub const LEVEL_PURGE_ENV: &str = "LAMBDA_VM_TREE_LEVEL_PURGE";

/// `auto` purges after a level once VmRSS reaches this share of the host
/// target. The p90 block's recursion reaches ≈ 94 GiB against a 110.7 GiB
/// target on a 128 GiB host (85 %), so the purges stay off there.
pub const LEVEL_PURGE_SHARE: f64 = 0.9;

/// What [`LEVEL_PURGE_ENV`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelPurge {
    Auto,
    Off,
    Always,
}

/// A value of [`LEVEL_PURGE_ENV`]; nonsense is an error.
pub fn parse_level_purge(value: Option<&str>) -> Result<LevelPurge, String> {
    match value.map(str::trim) {
        None | Some("" | "auto") => Ok(LevelPurge::Auto),
        Some("off") => Ok(LevelPurge::Off),
        Some("always") => Ok(LevelPurge::Always),
        Some(v) => Err(format!(
            "{LEVEL_PURGE_ENV} must be auto, off or always, got `{v}`"
        )),
    }
}

/// Whether to purge after a level: the setting, the block's memory pressure,
/// and the resident set against the target (no reading: no purge under
/// `auto`). `Err` says why `auto` skipped it.
fn level_decision(
    setting: LevelPurge,
    pressure: bool,
    resident: Option<u64>,
    target: u64,
) -> Result<(), &'static str> {
    match setting {
        LevelPurge::Off => Err("off"),
        LevelPurge::Always => Ok(()),
        LevelPurge::Auto if !pressure => Err("auto, no memory pressure"),
        LevelPurge::Auto => match resident {
            Some(r) if r as f64 >= LEVEL_PURGE_SHARE * target as f64 => Ok(()),
            Some(_) => Err("auto, the host has room"),
            None => Err("auto, no resident reading"),
        },
    }
}

/// After the block tree's level `level` (0 = the leaves): purge every arena
/// when [`LEVEL_PURGE_ENV`] says so against the host `target`, and print one
/// `ALLOC PURGE level-N` line through `say` (what it did, or why `auto`
/// skipped it; nothing for `off`). Returns the purge when it ran.
pub fn purge_after_level(level: usize, target: u64, say: &dyn Fn(&str)) -> Option<Purge> {
    let setting = match parse_level_purge(std::env::var(LEVEL_PURGE_ENV).ok().as_deref()) {
        Ok(s) => s,
        Err(why) => {
            say(&format!("ALLOC PURGE level-{level}: {why}; not purged"));
            return None;
        }
    };
    let pressure = PRESSURE.load(std::sync::atomic::Ordering::Relaxed);
    let resident = crate::lfm::program_budget::resident_bytes();
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if let Err(why) = level_decision(setting, pressure, resident, target) {
        if setting != LevelPurge::Off {
            say(&format!(
                "ALLOC PURGE level-{level}: skipped ({why}; VmRSS {} of the target {:.2} GiB)",
                resident.map_or("unread".to_string(), |r| format!("{:.2}", gib(r))),
                gib(target)
            ));
        }
        return None;
    }
    let purge = purge_all_arenas()?;
    say(&format!(
        "ALLOC PURGE level-{level}: {:.3}s · jemalloc resident {:.2} → {:.2} GiB",
        purge.secs,
        gib(purge.resident_before as u64),
        gib(purge.resident_after as u64)
    ));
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

/// The watermark: this share of the host target (the level purges' share,
/// [`LEVEL_PURGE_SHARE`]).
pub const WATERMARK_SHARE: f64 = LEVEL_PURGE_SHARE;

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
        let resident = crate::lfm::program_budget::resident_bytes();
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
        let after = crate::lfm::program_budget::resident_bytes();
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

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ The lib's test harness runs the CLI's compiled allocator options
    /// ([`NEVER_PURGE_CONF`], exported beside `TEST_ALLOC` in `lib.rs`): in a
    /// child process whose environment has no `_RJEM_MALLOC_CONF` (which
    /// would set the same options from outside, so a read-back could not tell
    /// them apart), jemalloc reads back both decay timers off and, on Linux,
    /// transparent huge pages for its extents and its metadata.
    #[test]
    fn the_lib_tests_run_the_clis_allocator_options() {
        let name = "alloc_purge::tests::the_lib_tests_allocator_options_in_a_process_of_its_own";
        let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args([
                "--exact",
                name,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env_remove("_RJEM_MALLOC_CONF")
            .env_remove("MALLOC_CONF")
            .env("ALLOC_OPTIONS_CHILD", "1")
            .output()
            .expect("the test binary runs");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "the allocator options child:\n{stdout}\n{stderr}"
        );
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

    /// `auto` (the default) purges at phase A's end and the base's end only
    /// under memory pressure, and says it skipped otherwise; never at `tree`;
    /// `off` purges nowhere; `all` and a list purge regardless of pressure.
    #[test]
    fn the_level_purge_knob_reads_auto_off_or_always() {
        assert_eq!(parse_level_purge(None), Ok(LevelPurge::Auto));
        assert_eq!(parse_level_purge(Some("")), Ok(LevelPurge::Auto));
        assert_eq!(parse_level_purge(Some("off")), Ok(LevelPurge::Off));
        assert_eq!(parse_level_purge(Some(" always ")), Ok(LevelPurge::Always));
        assert!(parse_level_purge(Some("yes")).is_err());
    }

    /// `auto` purges after a level only under memory pressure and with the
    /// host near its target; a host with room never purges.
    #[test]
    fn a_level_purge_needs_pressure_and_a_full_host() {
        const G: u64 = 1 << 30;
        let target = 100 * G;
        use LevelPurge::*;
        assert_eq!(level_decision(Auto, true, Some(95 * G), target), Ok(()));
        assert_eq!(level_decision(Auto, true, Some(90 * G), target), Ok(()));
        assert_eq!(
            level_decision(Auto, true, Some(89 * G), target),
            Err("auto, the host has room")
        );
        assert_eq!(
            level_decision(Auto, false, Some(99 * G), target),
            Err("auto, no memory pressure")
        );
        assert_eq!(
            level_decision(Auto, true, None, target),
            Err("auto, no resident reading")
        );
        assert_eq!(level_decision(Off, true, Some(99 * G), target), Err("off"));
        assert_eq!(level_decision(Always, false, Some(G), target), Ok(()));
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

    /// A fire that returned less than a GiB does not hold the next for the
    /// full spacing: one second on, the next may fire.
    #[test]
    fn a_fire_that_returned_little_lets_the_next_come_after_a_second() {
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
        assert_eq!(watermark_spacing(G - 1), WATERMARK_RETRY);
        assert!(fires(ms(1000), 0), "1 s after a fire that returned nothing");
        assert!(
            fires(ms(1500), G - 1),
            "1.5 s after one that returned just under 1 GiB"
        );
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
        if crate::lfm::program_budget::resident_bytes().is_some() {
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

    /// Room is the resident set and the headroom strictly under the line: at
    /// the line the purge runs.
    #[test]
    fn at_the_line_there_is_no_room() {
        const G: u64 = 1 << 30;
        let no_disk = Some(NoDisk {
            line: 90 * G,
            headroom: 16 * G,
        });
        assert!(has_room(no_disk, Some(74 * G - 1)));
        assert!(!has_room(no_disk, Some(74 * G)));
        assert!(!has_room(no_disk, Some(90 * G)));
        assert!(!has_room(no_disk, Some(u64::MAX)), "no overflow");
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

    /// A block without live regeneration has no line: it purges under pressure
    /// whatever its resident set.
    #[test]
    fn a_block_without_live_regeneration_has_no_room() {
        assert!(!has_room(None, Some(1 << 30)));
        assert!(!has_room(None, None));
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
