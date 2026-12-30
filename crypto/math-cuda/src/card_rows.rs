//! A group's upload under
//! `LAMBDA_VM_CARD_ROWS` (read once). Unset is `words`, the default (below);
//! `order` is the next item; `0` or `off` is the upload as it was before
//! (`DeviceColumns::upload_tables_today`), byte for byte and call for call.
//! The knob takes no other word. Every mode writes the same words.
//!
//! - `order`: every copy of the group first, then every kernel, then the one
//!   sync and the one check readback the upload already makes. Today each
//!   records table's copy waits, in stream order, for the table before it to
//!   be filled; beside a running commit each such wait costs up to what the
//!   commit has queued ahead (a probe beside a looping commit measured the
//!   table-by-table upload at about two commit periods, this order at 1.3).
//! - `words` (the default): `order`, and the card keeps the CPU chunks' logs
//!   it receives (an LRU cache of whole CPU tables,
//!   `LAMBDA_VM_CARD_ROWS_CACHE_MIB`, default 768, each entry promised to the
//!   backend's ledger) and fills a CPU table it already holds without copying
//!   its logs again (phase B's re-uploads).
//!
//! Nothing the verifier reads moves: the same tables, the same words. The
//! cache is emptied at a block's start and end ([`begin`], [`end`]) and only
//! ever holds a table's logs while every upload that read them has
//! synchronized: `words`' uploads take the cache's lock for their whole
//! length (`order`'s take none).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaSlice, DevicePtr};

use crate::columns::{DeviceColumns, TableClock, TableUpload};
use crate::device::{DeviceReservation, alloc_or_trim, backend};
use crate::fill::{CardDecode, CpuLogsOnCard, FillChecks, LogC, RecordsInput, Staged};

/// The knob's word.
pub const CARD_ROWS_ENV: &str = "LAMBDA_VM_CARD_ROWS";
/// The cache's budget in MiB.
pub const CARD_ROWS_CACHE_ENV: &str = "LAMBDA_VM_CARD_ROWS_CACHE_MIB";
const DEFAULT_CACHE_MIB: u64 = 768;

/// What a group's upload does ([`CARD_ROWS_ENV`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The upload as it was before this knob: each table's copy, then its
    /// kernel, table by table.
    Off,
    /// Every copy, then every kernel.
    Order,
    /// [`Mode::Order`] and CPU logs kept on the card: the default.
    Words,
}

impl Mode {
    /// The knob's reading: unset (or empty) or `words` is [`Mode::Words`],
    /// the default (measured on whole blocks against `order`: −0.42 s on a
    /// median one, −1.66 s on a large one); `order` is [`Mode::Order`];
    /// `0` or `off` is [`Mode::Off`]. Anything else (`derive`, `1` and
    /// `registers` among them) is refused.
    pub fn parse(word: Option<&str>) -> Result<Self, String> {
        match word.map(str::trim) {
            None | Some("") | Some("words") => Ok(Self::Words),
            Some("order") => Ok(Self::Order),
            Some("0") | Some("off") => Ok(Self::Off),
            Some(other) => Err(format!(
                "{CARD_ROWS_ENV}={other}: expected off, order or words"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Order => "order",
            Self::Words => "words",
        }
    }

    /// Whether the card keeps CPU logs.
    pub fn derives(self) -> bool {
        matches!(self, Self::Words)
    }
}

/// A test's override of the knob (0: none; 1 + the mode's index).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// The knob's reading, once a process ([`Mode::parse`]): its mode, or the
/// error naming the values it takes. A block prove refuses on the error
/// ([`setting`]), before any upload reads the mode.
fn from_env() -> &'static Result<Mode, String> {
    static FROM_ENV: OnceLock<Result<Mode, String>> = OnceLock::new();
    FROM_ENV.get_or_init(|| Mode::parse(std::env::var(CARD_ROWS_ENV).ok().as_deref()))
}

/// [`CARD_ROWS_ENV`]'s setting: the mode it names, or an error naming the
/// values it takes (`off`, `order`, `words`) for any other word, a stale
/// `derive`, `1` or `registers` among them. A block prove calls this at its
/// start and refuses on the error, so a stale word never runs as another mode.
pub fn setting() -> Result<Mode, String> {
    from_env().clone()
}

/// The mode this process uploads in. A word the knob does not take reads as
/// [`Mode::Off`] here, but a block prove has refused it first ([`setting`]);
/// the block's report line names the mode in force.
pub fn mode() -> Mode {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => return Mode::Off,
        2 => return Mode::Order,
        3 => return Mode::Words,
        _ => {}
    }
    from_env().clone().unwrap_or(Mode::Off)
}

/// A test's mode, over the knob's (`None` gives the knob back).
#[doc(hidden)]
pub fn set_mode_override(mode: Option<Mode>) {
    let v = match mode {
        None => 0,
        Some(Mode::Off) => 1,
        Some(Mode::Order) => 2,
        Some(Mode::Words) => 3,
    };
    OVERRIDE.store(v, Ordering::Relaxed);
}

fn budget_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        math::env_word::number::<u64>(CARD_ROWS_CACHE_ENV).unwrap_or(DEFAULT_CACHE_MIB) << 20
    })
}

// ---------------------------------------------------------------------------
// The counters a block's report reads.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Counters {
    groups: AtomicU64,
    order_refused: AtomicU64,
    declined: AtomicU64,
    cpu_hits: AtomicU64,
    cpu_copies: AtomicU64,
    cpu_kept: AtomicU64,
    evicted: AtomicU64,
    list_bytes: AtomicU64,
    records_bytes_spared: AtomicU64,
    log_bytes_spared: AtomicU64,
}

static COUNTERS: OnceLock<Counters> = OnceLock::new();

fn counters() -> &'static Counters {
    COUNTERS.get_or_init(Counters::default)
}

/// What the uploads under the knob did since the process started.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Groups uploaded in the knob's order; refused that order (no room to
    /// hold every copy at once: uploaded as today); declined by a check.
    pub groups: u64,
    pub order_refused: u64,
    pub declined: u64,
    /// CPU tables filled from the cache's logs; whose logs were copied; kept
    /// after; entries let go to make room.
    pub cpu_hits: u64,
    pub cpu_copies: u64,
    pub cpu_kept: u64,
    pub evicted: u64,
    /// Bytes of cycle lists sent; of records not sent; of CPU logs not sent.
    pub list_bytes: u64,
    pub records_bytes_spared: u64,
    pub log_bytes_spared: u64,
}

pub fn stats() -> Stats {
    let c = counters();
    let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
    Stats {
        groups: l(&c.groups),
        order_refused: l(&c.order_refused),
        declined: l(&c.declined),
        cpu_hits: l(&c.cpu_hits),
        cpu_copies: l(&c.cpu_copies),
        cpu_kept: l(&c.cpu_kept),
        evicted: l(&c.evicted),
        list_bytes: l(&c.list_bytes),
        records_bytes_spared: l(&c.records_bytes_spared),
        log_bytes_spared: l(&c.log_bytes_spared),
    }
}

fn add(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// The cache of CPU tables' logs.
// ---------------------------------------------------------------------------

/// A CPU table's logs on the card: cycles `[first, first + n)`, copied from
/// the logs whose [`Identity`] it records, with those logs' records held
/// alive (`hold`) for as long as the entry lives.
struct Entry {
    n: usize,
    identity: Identity,
    /// The records the logs were copied from: while the entry lives, their
    /// buffers can be neither freed nor handed back to the executor
    /// (`Arc::try_unwrap` fails on a shared buffer), so no other logs can
    /// come to lie at the address the identity names.
    _hold: Arc<dyn std::any::Any + Send + Sync>,
    logs: CudaSlice<LogC>,
    decode: Arc<CardDecode>,
    /// The upload that last read it.
    tick: u64,
    _room: DeviceReservation,
}

impl Entry {
    fn bytes(&self) -> u64 {
        (self.n * std::mem::size_of::<LogC>()) as u64
    }
}

#[derive(Default)]
struct Cache {
    /// By first cycle; ranges disjoint.
    entries: BTreeMap<u64, Entry>,
    tick: u64,
    bytes: u64,
}

/// One cache a card: its entries are that card's device buffers and ledger
/// promises, and each card's uploads queue on its own lock. The budget
/// (`LAMBDA_VM_CARD_ROWS_CACHE_MIB`) is per card.
static CACHE: crate::device::PerBackend<Mutex<Option<Cache>>> = crate::device::PerBackend::new();

/// Whether uploads keep CPU logs past their own group: only between a
/// block's [`begin`] and [`end`]. Outside one, a group keeps nothing.
static KEEPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A block's prove starts: the cache emptied, the counters zeroed, and logs
/// kept from here to [`end`].
pub fn begin() {
    clear();
    KEEPING.store(true, Ordering::Relaxed);
}

/// A block's prove ended: nothing more is kept, and the cache is emptied.
pub fn end() {
    KEEPING.store(false, Ordering::Relaxed);
    for slot in 0..crate::device::backend_slots() {
        *lock_slot(slot) = None;
    }
}

/// This thread's card's cache.
fn lock() -> std::sync::MutexGuard<'static, Option<Cache>> {
    lock_slot(crate::device::current_slot())
}

fn lock_slot(slot: usize) -> std::sync::MutexGuard<'static, Option<Cache>> {
    CACHE
        .cell(slot)
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The cache emptied and the counters zeroed: at a block's start and end, so
/// no prove reads another's logs and each block's report is its own. Its
/// entries' memory goes back in stream order.
pub fn clear() {
    for slot in 0..crate::device::backend_slots() {
        *lock_slot(slot) = None;
    }
    let c = counters();
    for counter in [
        &c.groups,
        &c.order_refused,
        &c.declined,
        &c.cpu_hits,
        &c.cpu_copies,
        &c.cpu_kept,
        &c.evicted,
        &c.list_bytes,
        &c.records_bytes_spared,
        &c.log_bytes_spared,
    ] {
        counter.store(0, Ordering::Relaxed);
    }
}

/// The block's report line (`BLOCK CARD ROWS: …`), from the counters and the
/// cache as they stand.
pub fn report_line() -> String {
    let s = stats();
    let (entries, bytes) = held();
    format!(
        "BLOCK CARD ROWS: mode {} · groups {} (order refused {}, declined {}) · CPU tables from the cache {}, copied {}, kept {}, let go {} · cycle lists {} B · records not sent {} B · CPU logs not sent {} B · cache {} entries, {} B, budget {} B",
        mode().name(),
        s.groups,
        s.order_refused,
        s.declined,
        s.cpu_hits,
        s.cpu_copies,
        s.cpu_kept,
        s.evicted,
        s.list_bytes,
        s.records_bytes_spared,
        s.log_bytes_spared,
        entries,
        bytes,
        budget_bytes()
    )
}

/// Entries held and their bytes, over both cards' caches.
pub fn held() -> (usize, u64) {
    (0..crate::device::backend_slots()).fold((0, 0), |(n, b), slot| {
        let cache = lock_slot(slot);
        let (m, c) = cache
            .as_ref()
            .map_or((0, 0), |c| (c.entries.len(), c.bytes));
        (n + m, b + c)
    })
}

// ---------------------------------------------------------------------------
// The upload.
// ---------------------------------------------------------------------------

/// What a table of the group is, once planned.
enum Plan {
    Wide,
    Narrow,
    /// Records copied and filled (CPU's too, its logs then perhaps kept).
    Records,
    /// A CPU table the cache holds: filled from its logs, nothing copied.
    CpuHit(u64),
}

/// A group's upload under [`Mode::Order`] or [`Mode::Words`]
/// ([`DeviceColumns::upload_tables`] calls it). `None` as
/// today's: the card declines and every reader takes the host's columns.
pub(crate) fn upload_tables(tables: &[TableUpload<'_>]) -> Option<DeviceColumns> {
    let mode = mode();
    let total: usize = tables.iter().map(TableUpload::cells).sum();
    if total == 0
        || tables.iter().any(|table| {
            matches!(table, TableUpload::Narrow(_)) && u32::try_from(table.cells()).is_err()
        })
    {
        return None;
    }
    // Only `words` reads and writes the cache: `order` takes
    // no lock, so its uploads overlap as today's do.
    let mut local = Cache::default();
    let mut guard = mode.derives().then(lock);
    let cache = match guard.as_mut() {
        Some(held) => held.get_or_insert_with(Cache::default),
        None => &mut local,
    };
    cache.tick += 1;
    let tick = cache.tick;
    let derive = mode.derives();

    // ---- the plan: what each table sends ----
    let mut plans: Vec<Plan> = Vec::with_capacity(tables.len());
    for table in tables {
        let plan = match table {
            TableUpload::Wide(_) => Plan::Wide,
            TableUpload::Narrow(_) => Plan::Narrow,
            TableUpload::Records(RecordsInput::Cpu {
                logs,
                decode,
                first_cycle,
                rows,
                ..
            }) if derive => {
                let n: usize = logs.iter().map(|p| p.len()).sum();
                let identity = Identity::of(logs);
                match cache.entries.get_mut(first_cycle) {
                    Some(e)
                        if e.n == n
                            && e.identity == identity
                            && Arc::ptr_eq(&e.decode, decode)
                            && n <= *rows =>
                    {
                        e.tick = tick;
                        Plan::CpuHit(*first_cycle)
                    }
                    _ => Plan::Records,
                }
            }
            _ => Plan::Records,
        };
        plans.push(plan);
    }

    // ---- room: the table store, every copy held at once, kept logs ----
    let be = backend().ok()?;
    let Some(room) = be.reserve(total as u64 * 8) else {
        crate::device::note_device_fallback();
        return None;
    };
    let staging: u64 = tables
        .iter()
        .zip(&plans)
        .map(|(table, plan)| match (table, plan) {
            (TableUpload::Records(records), Plan::Records) => records.bytes() as u64,
            (TableUpload::Narrow(packed), Plan::Narrow) => packed.bytes() as u64,
            _ => 0,
        })
        .sum();
    let Some(_staging) = (staging == 0)
        .then_some(None)
        .or_else(|| be.reserve(staging).map(Some))
    else {
        // Not room for every copy at once: today's upload, one table at a
        // time. The cache is left as it is.
        add(&counters().order_refused, 1);
        drop(guard);
        return DeviceColumns::upload_tables_today(tables);
    };
    crate::argue_probe::note_device(crate::argue_probe::Surface::Columns, total as u64 * 8);
    add(&counters().groups, 1);
    let stream = be.next_stream();
    // SAFETY: every element is written by the copies and kernels below.
    let mut buffer = unsafe { alloc_or_trim::<u64>(&stream, total) }.ok()?;
    // Declared after `buffer`, so it drops first: a copy already queued has
    // read its host buffer before an early return lets the caller free it.
    let mut drain = crate::device::DrainOnErr {
        stream: &stream,
        armed: true,
    };
    let mut spans = Vec::new();
    let mut checks = FillChecks::default();

    // ---- pass 1: every copy ----
    let mut staged: Vec<Option<Staged<'_>>> = Vec::with_capacity(tables.len());
    let mut at = 0usize;
    let mut offsets = Vec::with_capacity(tables.len());
    for (table, plan) in tables.iter().zip(&plans) {
        offsets.push(at);
        let mut s = None;
        match (table, plan) {
            (TableUpload::Wide(columns), _) => {
                for column in columns.iter() {
                    let mut slab = buffer.slice_mut(at..at + column.len());
                    crate::pinned::note_upload_from(
                        crate::pinned::UploadSource::Wide,
                        column.as_ptr().cast(),
                        column.len() * 8,
                    );
                    stream.memcpy_htod(*column, &mut slab).ok()?;
                    spans.push((at, column.len()));
                    at += column.len();
                }
                staged.push(None);
                continue;
            }
            (TableUpload::Narrow(_), _) => {}
            (
                TableUpload::Records(RecordsInput::Cpu {
                    decode,
                    logs,
                    sides,
                    ..
                }),
                Plan::CpuHit(key),
            ) => {
                let e = cache.entries.get(key)?;
                let (ptr, _record) = e.logs.device_ptr(&stream);
                add(&counters().cpu_hits, 1);
                add(
                    &counters().log_bytes_spared,
                    logs.iter()
                        .map(|p| std::mem::size_of_val(*p))
                        .sum::<usize>() as u64,
                );
                s = Some(Staged::Cpu {
                    logs: CpuLogsOnCard::Cached(ptr),
                    n: e.n,
                    decode: decode.as_ref(),
                    // Side records are never cached: they go up each time.
                    sides: crate::fill::upload_sides(&stream, sides, e.n).ok()?,
                });
            }
            (TableUpload::Records(records), _) => {
                if matches!(records, RecordsInput::Cpu { .. }) && derive {
                    add(&counters().cpu_copies, 1);
                }
                s = Some(crate::fill::stage(&stream, *records).ok()?);
            }
        }
        let (rows, cols) = match table {
            TableUpload::Narrow(packed) => (packed.rows(), packed.cols()),
            TableUpload::Records(records) => (records.rows(), records.cols()),
            TableUpload::Wide(_) => (0, 0),
        };
        spans.extend((0..cols).map(|k| (at + k * rows, rows)));
        at += rows * cols;
        staged.push(s);
    }

    // ---- pass 2: every kernel ----
    // `LAMBDA_VM_TRACE=uploads` times each kernel here (its copy was
    // made in pass 1).
    let mut clocks = Vec::new();
    for ((table, s), &offset) in tables.iter().zip(&staged).zip(&offsets) {
        match table {
            TableUpload::Wide(_) => {}
            TableUpload::Narrow(packed) => {
                let (rows, cols) = (packed.rows(), packed.cols());
                let mut slab = buffer.slice_mut(offset..offset + rows * cols);
                let clock = TableClock::start(&stream, false);
                crate::narrow::widen_col_major_into(&stream, be, *packed, rows, cols, &mut slab)
                    .ok()?;
                clocks.extend(clock.filter(|c| c.done.record(&stream).is_ok()));
            }
            TableUpload::Records(records) => {
                let Some(s) = s else { continue };
                let (rows, cols) = (records.rows(), records.cols());
                let mut slab = buffer.slice_mut(offset..offset + rows * cols);
                let clock = TableClock::start(&stream, true);
                crate::fill::launch_staged(&stream, s, rows, &mut slab, &mut checks).ok()?;
                clocks.extend(clock.filter(|c| c.done.record(&stream).is_ok()));
            }
        }
    }
    stream.synchronize().ok()?;
    drain.armed = false;
    drop(drain);
    clocks.into_iter().for_each(TableClock::add);
    if !checks.passed(&stream).ok()? {
        add(&counters().declined, 1);
        crate::device::note_device_fallback();
        return None;
    }

    // ---- keep this group's CPU logs ----
    if derive {
        for (table, s) in tables.iter().zip(staged.iter_mut()) {
            let TableUpload::Records(RecordsInput::Cpu {
                first_cycle,
                decode,
                logs,
                hold: Some(hold),
                ..
            }) = table
            else {
                continue;
            };
            let Some(Staged::Cpu {
                logs: CpuLogsOnCard::Owned(_),
                ..
            }) = s
            else {
                continue;
            };
            let Some(Staged::Cpu {
                logs: CpuLogsOnCard::Owned(slice),
                n,
                ..
            }) = s.take()
            else {
                continue;
            };
            let kept = Kept {
                identity: Identity::of(logs),
                hold: Arc::clone(hold),
                decode: Arc::clone(decode),
            };
            keep(cache, be, *first_cycle, n, slice, kept, tick);
        }
    }
    drop(guard);
    Some(DeviceColumns::from_parts(stream, buffer, spans, room))
}

/// What a CPU table's logs are taken to be when the cache is asked for them:
/// how many, where on the host each piece starts and ends, and a fingerprint
/// of their contents. A held entry serves a table only when all of it is
/// equal ([`Identity::of`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    pub n: usize,
    /// Each piece's host address and length.
    pub pieces: Vec<(usize, usize)>,
    pub print: u64,
}

/// Logs a fingerprint reads: every log's first and last 64, and at most
/// this many more, evenly spaced, five words each.
pub const PRINT_SAMPLES: usize = 4096;

impl Identity {
    pub fn of(logs: &[&[LogC]]) -> Self {
        let n: usize = logs.iter().map(|p| p.len()).sum();
        let pieces = logs
            .iter()
            .map(|p| (p.as_ptr() as usize, p.len()))
            .collect();
        Self {
            n,
            pieces,
            print: fingerprint(logs, n),
        }
    }
}

/// A sampled fingerprint of `n` logs in `logs`' pieces (a mix of the count,
/// the first and last 64 logs, and up to [`PRINT_SAMPLES`] logs evenly
/// spaced between, every word of each). Not a hash of every byte: the
/// identity's addresses and the entry's held records are what make a stale
/// hit impossible; the fingerprint catches logs rewritten in place.
pub fn fingerprint(logs: &[&[LogC]], n: usize) -> u64 {
    let at = |mut i: usize| -> Option<&LogC> {
        for p in logs {
            if i < p.len() {
                return p.get(i);
            }
            i -= p.len();
        }
        None
    };
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ n as u64;
    let mut mix = |w: u64| {
        h = (h ^ w).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
    };
    let stride = (n / PRINT_SAMPLES).max(1);
    let edges = (0..n.min(64)).chain(n.saturating_sub(64)..n);
    for i in edges.chain((64..n.saturating_sub(64)).step_by(stride)) {
        if let Some(l) = at(i) {
            mix(i as u64);
            for w in [l.current_pc, l.next_pc, l.src1_val, l.src2_val, l.dst_val] {
                mix(w);
            }
        }
    }
    h
}

/// What an entry keeps besides the logs on the card.
struct Kept {
    identity: Identity,
    hold: Arc<dyn std::any::Any + Send + Sync>,
    decode: Arc<CardDecode>,
}

/// `logs` (cycles `[first, first + n)`) kept in the cache, entries this
/// upload did not read let go, least recently read first, to make room within
/// the budget and the ledger. Not kept outside a block ([`begin`]), nor when
/// no room is made.
fn keep(
    cache: &mut Cache,
    be: &crate::device::Backend,
    first: u64,
    n: usize,
    logs: CudaSlice<LogC>,
    kept: Kept,
    tick: u64,
) {
    let bytes = (n * std::mem::size_of::<LogC>()) as u64;
    if !KEEPING.load(Ordering::Relaxed)
        || bytes > budget_bytes()
        || cache.entries.contains_key(&first)
    {
        return;
    }
    while cache.bytes + bytes > budget_bytes() {
        let Some((&victim, _)) = cache
            .entries
            .iter()
            .filter(|(_, e)| e.tick < tick)
            .min_by_key(|(_, e)| e.tick)
        else {
            return;
        };
        if let Some(e) = cache.entries.remove(&victim) {
            cache.bytes -= e.bytes();
            add(&counters().evicted, 1);
        }
    }
    let Some(room) = be.reserve(bytes) else {
        return;
    };
    cache.bytes += bytes;
    add(&counters().cpu_kept, 1);
    cache.entries.insert(
        first,
        Entry {
            n,
            identity: kept.identity,
            _hold: kept.hold,
            logs,
            decode: kept.decode,
            tick,
            _room: room,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_knob_reads_its_words_and_refuses_the_rest() {
        // Unset is the default, words.
        assert_eq!(Mode::parse(None), Ok(Mode::Words));
        assert_eq!(Mode::parse(Some("")), Ok(Mode::Words));
        assert_eq!(Mode::parse(Some(" words ")), Ok(Mode::Words));
        assert_eq!(Mode::parse(Some("0")), Ok(Mode::Off));
        assert_eq!(Mode::parse(Some("off")), Ok(Mode::Off));
        assert_eq!(Mode::parse(Some("order")), Ok(Mode::Order));
        // The removed settings are refused like any other word, by a message
        // that names the knob's words.
        for bad in ["derive", " derive ", "1", "registers", "yes", "Derive", "2"] {
            let err = Mode::parse(Some(bad)).expect_err(bad);
            assert!(err.contains(CARD_ROWS_ENV), "{err}");
            assert!(err.contains("off, order or words"), "{err}");
        }
        assert!(!Mode::Order.derives() && !Mode::Off.derives());
        assert!(Mode::Words.derives());
        assert_eq!(DEFAULT_CACHE_MIB, 768);
    }

    fn logs(n: u64) -> Vec<LogC> {
        (0..n)
            .map(|i| LogC {
                current_pc: 4 * i,
                next_pc: 4 * i + 4,
                src1_val: i,
                src2_val: 2 * i,
                dst_val: 3 * i,
            })
            .collect()
    }

    /// The cache's mutant at the level of its key: the same buffer, at the
    /// same address with the same length, holding other logs, is another
    /// identity, so a held entry cannot serve it. (The cache itself cannot be
    /// handed that case without writing through a shared buffer: an entry
    /// holds its records alive, so nothing else can lie at its address.)
    #[test]
    fn the_same_address_with_other_logs_is_another_identity() {
        let n = 3 * PRINT_SAMPLES as u64 + 777;
        let mut v = logs(n);
        let held = Identity::of(&[&v[..]]);
        let addr = v.as_ptr();
        assert_eq!(Identity::of(&[&v[..]]), held, "the same logs: a hit");
        // The first and the last log are always read; so is every
        // `stride`-th between (the sampled ones).
        let stride = (v.len() / PRINT_SAMPLES).max(1);
        for at in [0, v.len() - 1, 64 + 5 * stride] {
            v[at].dst_val ^= 1;
            let now = Identity::of(&[&v[..]]);
            assert_eq!(v.as_ptr(), addr);
            assert_eq!(now.pieces, held.pieces, "same address, same length");
            assert_ne!(now, held, "log {at} rewritten in place must miss");
            v[at].dst_val ^= 1;
        }
        // Every log rewritten (a test's fault on a CPU chunk's values).
        for l in v.iter_mut() {
            l.src1_val ^= 0xdead;
        }
        assert_ne!(Identity::of(&[&v[..]]), held);
        // The same logs elsewhere (a regenerated window): another address.
        let copy = logs(n);
        assert_ne!(Identity::of(&[&copy[..]]), held);
        // The same logs cut into other pieces: another identity too.
        let (a, b) = copy.split_at(1000);
        assert_ne!(Identity::of(&[a, b]), Identity::of(&[&copy[..]]));
    }
}
