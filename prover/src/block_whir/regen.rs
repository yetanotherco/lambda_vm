//! Regeneration on the WHIR block (D-WHIR-NODISK, #1013's D-REGEN): the shadow
//! regenerator, and live regeneration.
//!
//! `LAMBDA_VM_BLOCK_REGEN=shadow` runs the sequential regenerator beside phase
//! B and drops nothing. Phase A records, per streamed chunk, a [`Recipe`]:
//! which chunk it is, the windows it spans, its place in the hand-out (its
//! rank, which is also its place in the packer's order, so in the groups), and
//! the digest of its packed columns taken on the layout thread that generated
//! them. Phase B re-executes the run from the start on threads of its own,
//! walks it with the regeneration walk ([`RegenBuilder`]), generates every
//! chunk that has a recipe as phase A did, checks its digest, and throws it
//! away. It reports the mismatches, its CPU, and when each chunk would have
//! been ready against phase B's groups as they ran, in the order they ran and
//! with the groups that hold no streamed chunk first ([`Plan`]). The proof is
//! the one the knob's absence makes.
//!
//! `auto` and `always` are live regeneration (#1013's R2, its no-disk P1):
//! phase A drops a streamed chunk instead of keeping it once the `auto` rule
//! would move a table off the host (`always`: every one), and
//! phase B's regenerator ([`run_live`]) deposits each into its slot, paced by
//! the groups that take them ([`stark::multilinear_block::BlockRegen`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::call_tables::CallTable;
use crate::tables::trace_builder::RestHeader;
use executor::elf::Elf;
use executor::vm::execution::Executor;
use stark::regen::{RegenError, RegenProducer, RegenSlot, RegenWindow};

use crate::Error;
use crate::tables::gpack::TraceForm;
use crate::tables::trace_builder::{ChunkJob, RegenBuilder, RegenFamily, RestRegen, StreamTable};

const GIB: f64 = (1u64 << 30) as f64;

/// What phase B does with the streamed chunks (`LAMBDA_VM_BLOCK_REGEN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum RegenMode {
    /// `off` (and unset): nothing is recorded or regenerated.
    Off,
    /// `shadow`: phase A records every streamed chunk's recipe, and phase B
    /// regenerates each beside the prove, checks it and throws it away.
    Shadow,
    /// `auto`: once the rule against the host's memory target
    /// ([`super::drop_wanted`]) would move a table off the host, a streamed
    /// chunk is dropped (and the parked ones are dropped back), and phase B
    /// rebuilds the dropped ones. A block that never arms drops nothing.
    Auto,
    /// `always`: every streamed chunk is dropped and rebuilt — the
    /// byte-identity test mode, not a policy.
    Always,
}

impl RegenMode {
    /// Whether phase A drops chunks for phase B to rebuild.
    pub fn live(self) -> bool {
        matches!(self, Self::Auto | Self::Always)
    }
}

/// [`RegenMode`] from `LAMBDA_VM_BLOCK_REGEN` alone (unset: `off`); any other
/// value is refused (an error, never a panic). The production default is
/// `auto` when the knob is unset ([`production_regen`]).
pub(crate) fn regen_mode() -> Result<RegenMode, Error> {
    parse_regen_mode(super::cluster::tcp::setting("LAMBDA_VM_BLOCK_REGEN").as_deref())
}

/// [`crate::block_whir::BlockOptions::production`]'s regeneration
/// ([`production_regen_from`] of the knob).
pub(crate) fn production_regen() -> Option<RegenMode> {
    production_regen_from(std::env::var("LAMBDA_VM_BLOCK_REGEN").ok().as_deref())
}

/// The production default (#1013's 1a9853790): unset, regeneration is `auto`:
/// whenever it arms, the tables phase B can build again (the streamed chunks,
/// KECCAK_RND's and LT's) are dropped and rebuilt in phase B, and the rest
/// stays; except under the slot plan, where `auto` holds every table and the
/// memory plan refuses a block past its target ([`regen_off`]). A set knob is read when the prove starts (`None`, so a value it does
/// not know refuses the prove).
pub(crate) fn production_regen_from(regen: Option<&str>) -> Option<RegenMode> {
    match regen {
        Some(_) => None,
        None => Some(RegenMode::Auto),
    }
}

/// Why a prove under route 2's slot plan drops no table.
pub(crate) const REGEN_OFF_UNDER_SLOTS: &str =
    "live regeneration is off under route 2's slot plan (groups close out of hand-out order)";

/// Whether a prove whose groups the slot plan cuts (`slots`) must drop no table. Live regeneration
/// finds a dropped table by its place in the hand-out and rebuilds them in that order; the slot
/// plan holds tables back to the finish, so a place names another table (the prove then fails at
/// its digest), and phase B takes them in another order than the window lets them in. Both need an
/// answer before it is on again: with the places alone right, a block with more dropped than the
/// window holds would wait forever. `auto` then holds every table, under the memory plan's
/// refusal ([`MemoryPlan::held`]); `always` is refused. `shadow` drops nothing.
pub(crate) fn regen_off(mode: RegenMode, slots: bool) -> Result<bool, Error> {
    if slots && mode == RegenMode::Always {
        return Err(Error::Prover(format!(
            "LAMBDA_VM_BLOCK_REGEN=always: {REGEN_OFF_UNDER_SLOTS}: refused"
        )));
    }
    Ok(slots && mode.live())
}

/// The warning of a run whose memory no plan checks and whose tables must all be held
/// ([`regen_off`]), once its forecast passes the line where it would have dropped some.
pub(crate) fn uncovered_line(forecast: u64, target: u64) -> String {
    format!(
        "BLOCK MEMORY WARNING: the block's forecast, {:.2} GiB, is past {}/{} of the host's target, \
         {:.2} GiB: no memory plan covers this configuration and every table is held, so the block \
         goes on and may run out of memory",
        forecast as f64 / GIB,
        super::PRESSURE_SHARE.0,
        super::PRESSURE_SHARE.1,
        target as f64 / GIB,
    )
}

/// The `BLOCK REGEN mode` line: the mode a prove runs, its knob as set (the
/// production default is `auto` when `LAMBDA_VM_BLOCK_REGEN` is unset), and
/// `no disk` when live regeneration runs, or why it does not (`off`,
/// [`regen_off`]).
pub(crate) fn regen_mode_line(
    mode: RegenMode,
    live: bool,
    off: bool,
    regen: Option<&str>,
) -> String {
    let knob = |name: &str, value: Option<&str>| match value {
        Some(v) => format!("{name}={}", v.trim()),
        None => format!("{name} unset"),
    };
    format!(
        "BLOCK REGEN mode: {mode:?} · {}{}",
        knob("LAMBDA_VM_BLOCK_REGEN", regen),
        if off {
            format!(" · every table held: {REGEN_OFF_UNDER_SLOTS}")
        } else if live {
            " · no disk".to_string()
        } else {
            String::new()
        }
    )
}

/// [`regen_mode`] from the knob's `value`.
pub(crate) fn parse_regen_mode(value: Option<&str>) -> Result<RegenMode, Error> {
    match value.map(str::trim) {
        None | Some("off") => Ok(RegenMode::Off),
        Some("shadow") => Ok(RegenMode::Shadow),
        Some("auto") => Ok(RegenMode::Auto),
        Some("always") => Ok(RegenMode::Always),
        Some(other) => Err(Error::Prover(format!(
            "LAMBDA_VM_BLOCK_REGEN must be `off`, `shadow`, `auto` or `always`, got `{other}`"
        ))),
    }
}

/// The regenerator's window: the bytes it may hold deposited ahead of the
/// groups that take them, counted from the window's frontier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum AheadPolicy {
    /// `LAMBDA_VM_BLOCK_REGEN_AHEAD_GIB`: these bytes, the whole prove.
    Fixed(u64),
    /// Unset: [`adaptive_ahead`], read by a pacer beside the regenerator.
    Adaptive,
}

impl AheadPolicy {
    /// The window before the pacer's first reading.
    pub(crate) fn initial(self) -> u64 {
        match self {
            AheadPolicy::Fixed(bytes) => bytes,
            AheadPolicy::Adaptive => AHEAD_FLOOR,
        }
    }
}

/// The adaptive window's floor: the window it replaced (the spill read-back's).
pub(crate) const AHEAD_FLOOR: u64 = 4 << 30;
/// Its cap: the smallest window with which phase B's takers did not wait at
/// T200 (RYZEN 052: 0.0 s at 16 and 32 GiB, 3.02 s at 4).
pub(crate) const AHEAD_CAP: u64 = 16 << 30;
/// What it leaves below the run's peak.
pub(crate) const AHEAD_MARGIN: u64 = 4 << 30;

/// [`AheadPolicy`] from `LAMBDA_VM_BLOCK_REGEN_AHEAD_GIB`.
pub(crate) fn ahead_policy() -> AheadPolicy {
    ahead_policy_from(
        std::env::var("LAMBDA_VM_BLOCK_REGEN_AHEAD_GIB")
            .ok()
            .as_deref(),
    )
}

/// [`ahead_policy`] from the knob's `value`: a size in GiB fixes the window;
/// unset or unreadable, it is adaptive.
pub(crate) fn ahead_policy_from(value: Option<&str>) -> AheadPolicy {
    value
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|g| g.is_finite() && *g >= 0.0)
        .map_or(AheadPolicy::Adaptive, |g| {
            AheadPolicy::Fixed((g * GIB) as u64)
        })
}

/// The adaptive window: what the run's peak resident set `hwm` leaves above
/// its resident set now (`rss`, the window's own `parked` deposits left out),
/// less [`AHEAD_MARGIN`], clamped to [[`AHEAD_FLOOR`], [`AHEAD_CAP`]]. Above
/// the floor the window holds only memory the run has already reached, so it
/// never raises the run's peak; phase A sets that peak, and phase B holds far
/// less (RYZEN 049 at T200: 72.5 GiB against 15–21).
pub(crate) fn adaptive_ahead(hwm: u64, rss: u64, parked: u64) -> u64 {
    let base = rss.saturating_sub(parked);
    hwm.saturating_sub(base)
        .saturating_sub(AHEAD_MARGIN)
        .clamp(AHEAD_FLOOR, AHEAD_CAP)
}

/// The process's peak and current resident sets (`VmHWM`, `VmRSS`), where
/// `/proc/self/status` gives them.
fn resident() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib = |key: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            .map(|k| k << 10)
    };
    // Less the page-locked pool's unused part, as the drop rule reads them.
    let unused = multilinear::pinned::unused_pool_bytes();
    Some((
        kib("VmHWM:")?.saturating_sub(unused),
        kib("VmRSS:")?.saturating_sub(unused),
    ))
}

/// How often the pacer reads the host.
const PACE: std::time::Duration = std::time::Duration::from_millis(250);

/// The least the pacer moves the window by. A smaller move is the window's own
/// churn, not the host's: a chunk taken or deposited (≈ 0.1 GiB at p90), whose
/// pages the allocator keeps (RYZEN 057 at p90 with no step: 109 shrinks and 28
/// grows in 455 readings).
pub(crate) const PACE_STEP: u64 = 1 << 30;

/// The pacer's next window from the current one (`now`, whole steps) and the
/// reading (`reading`, [`adaptive_ahead`]): the reading rounded down to whole
/// steps, taken only once the reading is a step or more away from the window
/// either way. So the window stays under a step above the reading (the run's
/// peak less [`AHEAD_MARGIN`] is still never passed, a step to spare), and a
/// reading that churns inside a step of it moves nothing.
pub(crate) fn paced_ahead(now: u64, reading: u64) -> u64 {
    if now >= reading.saturating_add(PACE_STEP) || now.saturating_add(PACE_STEP) <= reading {
        reading / PACE_STEP * PACE_STEP
    } else {
        now
    }
}

/// What the pacer set the window to, and how often it moved it each way (an
/// oscillating window is a finding even when phase B never waits).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PacerReport {
    pub(crate) first: Option<u64>,
    pub(crate) most: u64,
    pub(crate) last: u64,
    pub(crate) readings: usize,
    pub(crate) grew: usize,
    pub(crate) shrank: usize,
}

/// The adaptive window's pacer: until `window` closes, every [`PACE`] it
/// moves the window to [`adaptive_ahead`] of the process's resident sets, in
/// [`paced_ahead`]'s steps.
fn pace(window: &RegenWindow, gate: Option<&AtomicBool>) -> PacerReport {
    let mut report = PacerReport::default();
    // Started before phase A's end (N4c): the early pacer sizes the window
    // until phase B starts; this one paces from then.
    while gate.is_some_and(|gate| !gate.load(Ordering::Acquire)) && !window.is_closed() {
        std::thread::sleep(PACE);
    }
    while !window.is_closed() {
        if let Some((hwm, rss)) = resident() {
            let now = window.ahead();
            let ahead = paced_ahead(now, adaptive_ahead(hwm, rss, window.parked()));
            if ahead != now {
                if ahead > now {
                    report.grew += 1;
                } else {
                    report.shrank += 1;
                }
                window.set_ahead(ahead);
            }
            report.first.get_or_insert(ahead);
            report.most = report.most.max(ahead);
            report.last = ahead;
            report.readings += 1;
        }
        std::thread::sleep(PACE);
    }
    report
}

/// The `BLOCK REGEN window pacer` line.
pub(crate) fn pacer_line(policy: AheadPolicy, report: Option<&PacerReport>) -> String {
    match (policy, report) {
        (AheadPolicy::Fixed(bytes), _) => format!(
            "BLOCK REGEN window pacer: fixed {:.2} GiB (LAMBDA_VM_BLOCK_REGEN_AHEAD_GIB)",
            bytes as f64 / GIB
        ),
        (AheadPolicy::Adaptive, Some(r)) if r.readings > 0 => format!(
            "BLOCK REGEN window pacer: adaptive (VmHWM − (VmRSS − parked) − {:.0} GiB, in [{:.0}, \
             {:.0}] GiB, steps of {:.0} GiB) · first {:.2} GiB · most {:.2} GiB · last {:.2} GiB · {} readings · grew {} \
             times · shrank {} times",
            AHEAD_MARGIN as f64 / GIB,
            AHEAD_FLOOR as f64 / GIB,
            AHEAD_CAP as f64 / GIB,
            PACE_STEP as f64 / GIB,
            r.first.unwrap_or(0) as f64 / GIB,
            r.most as f64 / GIB,
            r.last as f64 / GIB,
            r.readings,
            r.grew,
            r.shrank
        ),
        (AheadPolicy::Adaptive, _) => format!(
            "BLOCK REGEN window pacer: adaptive, no readings (no /proc/self/status) · {:.2} GiB",
            AHEAD_FLOOR as f64 / GIB
        ),
    }
}

/// `LAMBDA_VM_BLOCK_REGEN_REST_AHEAD_GIB` (default 4): the bytes the rest's
/// regenerator (N3) may hold deposited ahead of the groups that take them. Under
/// phase B's interleaved order it supplies only its share of phase B's pace, so
/// a small window suffices (D-WHIR-NODISK § N3.2).
pub(crate) fn rest_ahead_bytes() -> u64 {
    gib_knob("LAMBDA_VM_BLOCK_REGEN_REST_AHEAD_GIB", 4.0)
}

/// The streamed groups phase B takes ahead of the rest's first when it
/// rebuilds both classes ([`regen_lead`]).
pub(crate) const REGEN_LEAD: usize = 4;

/// `LAMBDA_VM_BLOCK_REGEN_LEAD` (default [`REGEN_LEAD`]; `0` is the plain
/// interleave): how many groups of the streamed chunks' class phase B takes
/// before it starts interleaving the two rebuilt classes. The rest's
/// regenerator starts with phase B, from phase A's final drops, and its first
/// group's tables take it about a second and a half; the streamed chunks' has
/// started before. With one streamed group ahead of it, the rest's first group
/// waited 0.31-0.45 s at the median (measured on a 118 GiB host with one RTX
/// 5090).
pub(crate) fn regen_lead() -> usize {
    math::env_word::number::<usize>("LAMBDA_VM_BLOCK_REGEN_LEAD")
        .filter(|n| *n <= 64)
        .unwrap_or(REGEN_LEAD)
}

/// `LAMBDA_VM_BLOCK_REGEN_RESERVE_GIB` (default 10, #1013's): the host bytes
/// `auto` reserves for the regenerator in phase B once regeneration is armed —
/// its walk state, windows, jobs and generators' outputs, and the columns
/// deposited ahead of their groups. Never added unarmed.
pub(crate) fn regen_reserve_bytes() -> u64 {
    gib_knob("LAMBDA_VM_BLOCK_REGEN_RESERVE_GIB", 10.0)
}

/// What fixes a block's peak: its cycles, and its tables once the finish has
/// stated them and built none. During the walk the tables are not known yet, and
/// the forecast is then read from the cycles alone ([`cycles_hold`]), which can be a
/// little over the one the tables give.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Workload {
    pub(super) cycles: u64,
    /// What every table the header states costs ([`TABLE_COSTS`]).
    pub(super) tables: TableCost,
}

/// What a block's tables cost the host, summed over its kinds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TableCost {
    /// MiB of packed columns held until phase B opens them.
    held: u64,
    /// Thousands of instructions the tables add to level 1's program.
    level1: u64,
    /// MiB the finish has touched beside the held columns by phase A's end:
    /// its operation lists and the columns it builds.
    finish: u64,
}

/// [`TableCost`] of one table of each kind: `(kind, held, level 1, finish)`.
///
/// Fitted to 65 proves on one card, each in a process of its own: 16 mainnet
/// blocks, 29 full blocks of one opcode or precompile, and 20 loops of one or a
/// few instruction families, of 3 to 647 M cycles. Each column is fitted to its own
/// reading (the held columns, level 1's instructions, the resident set at phase
/// A's end), never under a run's, with a floor for a kind few runs hold. The
/// finish's is read with the memory target near what the block needs, where the
/// allocator gives freed pages back ([`super::PRESSURE_SHARE`]): with a target
/// far above it, a block keeps them and can peak several GiB higher.
/// The BLAKE2B kinds' finish was read on the eight mainnet blocks with BLAKE2b calls,
/// of 38 to 183 round tables, each alone and right after a long block, and at 227 round
/// tables: it holds every reading, with [`BLAKE2B_ONCE`]. A further BLAKE2B table is at
/// the dearest cost of the other call kinds, and no reading shows it needs that much:
/// with two and with four such tables the finish took less than the other kinds alone
/// are charged. A round table's held columns are as wide as its words: 189 MiB on those
/// blocks, 212 on blocks of nothing but BLAKE2b. The cost is between the two: 1.6 GiB
/// short at 227 such tables, which the margin holds, as it would up to 400.
/// These costs are the one-card forecast's alone. Pairs and two cards have no forecast:
/// there the check before the round tables are built refuses what does not fit
/// (`blake2b::admit`), and here it still comes first.
/// A KECCAK_RND table's cost holds its share of its group's LOCAL_BYTES table.
///
/// Priced by analogy, not measured: the two P-256 kinds ([`UNPRICED`]), which the
/// block guest does not call. Measure them before it does: the guess reads tens of
/// GiB high on a block full of such calls.
const TABLE_COSTS: [(&str, u64, u64, u64); 40] = [
    ("ARITH256", 112, 168, 18),
    ("ARITH256_DIV", 71, 128, 18),
    ("ARITH256_WIDE", 31, 127, 18),
    ("BLAKE2B", 31, 127, 195),
    ("BLAKE2B_ROUND", 205, 217, 127),
    ("BN254", 31, 120, 20),
    ("BRANCH", 121, 32, 18),
    ("BSWAP64", 31, 127, 18),
    ("BYTEWISE", 40, 119, 204),
    ("COPY_W", 77, 124, 171),
    ("CPU", 116, 59, 2),
    ("CPU32", 31, 420, 403),
    ("DVRM", 31, 142, 100),
    ("ECDAS", 76, 69, 195),
    ("ECDAS_BN254", 42, 59, 18),
    ("ECDAS_P256", 189, 357, 195),
    ("ECREC_W", 31, 120, 20),
    ("EQ", 31, 297, 96),
    ("FP254", 31, 130, 18),
    ("FP2_254", 102, 185, 58),
    ("FP2_381", 147, 231, 101),
    ("FP381", 57, 96, 54),
    ("JUMPDEST", 31, 120, 20),
    ("KECCAK_RND", 2, 150, 2),
    ("KECCAK_W", 31, 120, 20),
    ("LT", 31, 239, 18),
    ("MEMW_R", 63, 226, 18),
    ("MEMW_W", 79, 17, 49),
    ("MEM_LOAD2W", 85, 126, 18),
    ("MEM_LOAD8", 52, 55, 18),
    ("MEM_LOADW", 31, 125, 18),
    ("MEM_STORE2W", 31, 124, 18),
    ("MEM_STORE8", 31, 44, 18),
    ("MEM_STOREW", 34, 199, 18),
    ("MUL", 119, 263, 260),
    ("P256V", 189, 357, 195),
    ("SHA256", 31, 125, 18),
    ("SHA256_ROUND", 31, 357, 43),
    ("SHA256_SCHEDULE", 31, 125, 18),
    ("SHIFT", 63, 102, 18),
];

/// A page table's part of the finish, MiB.
const PAGE_FINISH: u64 = 2;

/// What the finish of a block with any BLAKE2b call takes beyond its tables' costs,
/// MiB. Once a block is ASSUMED: every block that shows it has one BLAKE2B table. The
/// two with two and four tables show no more of it, and a further table takes 65,536
/// more calls, over 60 M cycles of the guest.
const BLAKE2B_ONCE: u64 = 2505;

/// The kinds whose first table costs nothing. The fit had no cost of their own for
/// them, and it covers every prove that has one such table all the same: all 45
/// blocks of the fit have a KECCAK_W, an ECREC_W and a JUMPDEST table, and 6 of them
/// a BN254 table. Only a kind's further tables are charged.
const FIRST_HELD: [&str; 4] = ["BN254", "ECREC_W", "JUMPDEST", "KECCAK_W"];

/// [`TABLE_COSTS`]' line of a kind in the ordinary packing. Level 1's cost follows the
/// groups: a slot group takes one table of these kinds, so there each brings most of a
/// group, and an ordinary group takes tens of them. Read on two blocks of SHA-256 calls
/// of 1 KiB, 1,474 and 1,556 of these tables in 56 groups. Level 1 walks their groups in
/// 15.1 k instructions a table; 17 k holds it with no help from the other kinds' lines.
/// The held columns (13.6 to 13.8 MiB) and the finish (3.3 to 4.6 MiB) are what the other
/// kinds' lines leave of the readings: read them again when those lines change. A BSWAP64
/// table took at most 10 k instructions on a block of 60 M gas of PUSH32, which has 144 of
/// them: an ordinary group takes 102. The other kinds keep their line, a slot group's.
const ORDINARY_COSTS: [(&str, u64, u64, u64); 3] = [
    ("SHA256_ROUND", 14, 17, 5),
    ("SHA256_SCHEDULE", 14, 17, 5),
    ("BSWAP64", 31, 12, 18),
];

/// The cost of a kind no run measured, or without a line in [`TABLE_COSTS`]
/// (the tests refuse one): the most a measured call kind takes of each.
const UNPRICED: (u64, u64, u64) = (189, 357, 195);

impl std::fmt::Display for TableCost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "held {} MiB, level 1 {} k instructions, finish {} MiB",
            self.held, self.level1, self.finish
        )
    }
}

impl TableCost {
    /// Whether every part has a cost, as a header's tables do.
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn priced(&self) -> bool {
        self.held > 0 && self.level1 > 0 && self.finish > 0
    }

    /// The cost of the `tables` tables of `kind`, all it has, in a run packed the
    /// `ordinary` way or in slot groups.
    fn add(&mut self, kind: &str, tables: u64, ordinary: bool) {
        let tables = tables.saturating_sub(u64::from(FIRST_HELD.contains(&kind)));
        let (held, level1, finish) = ORDINARY_COSTS
            .iter()
            .filter(|_| ordinary)
            .chain(&TABLE_COSTS)
            .find(|cost| cost.0 == kind)
            .map_or(UNPRICED, |cost| (cost.1, cost.2, cost.3));
        self.held = self.held.saturating_add(tables.saturating_mul(held));
        self.level1 = self.level1.saturating_add(tables.saturating_mul(level1));
        self.finish = self.finish.saturating_add(tables.saturating_mul(finish));
        if kind == "BLAKE2B" && tables > 0 {
            self.finish = self.finish.saturating_add(BLAKE2B_ONCE);
        }
    }

    /// The cost of every table `header` states, but the once-a-block ones,
    /// which [`tables_hold`]'s constants hold. `ordinary`: how the run is packed.
    fn of(header: &RestHeader, ordinary: bool) -> Self {
        let crate::TableCounts {
            cpu,
            lt,
            memw: _,
            memw_aligned: _,
            load: _,
            mul,
            dvrm,
            shift,
            branch,
            memw_register,
            eq,
            bytewise,
            store: _,
            cpu32,
            keccak,
            keccak_rnd,
            ecsm: _,
            ecdas,
            hint: _,
            copy,
            blake3: _,
            is_wh: _,
            ecrec,
        } = header.table_counts;
        let mut cost = Self::default();
        for (kind, tables) in [
            ("CPU", cpu),
            ("LT", lt),
            ("MUL", mul),
            ("DVRM", dvrm),
            ("SHIFT", shift),
            ("BRANCH", branch),
            ("MEMW_R", memw_register),
            ("EQ", eq),
            ("BYTEWISE", bytewise),
            ("CPU32", cpu32),
            ("KECCAK_W", keccak),
            ("KECCAK_RND", keccak_rnd),
            ("ECDAS", ecdas),
            ("COPY_W", copy),
            ("ECREC_W", ecrec),
        ] {
            cost.add(kind, tables as u64, ordinary);
        }
        for (kind, tables) in super::WORD_TABLES.iter().zip(header.word_counts) {
            cost.add(kind, tables as u64, ordinary);
        }
        for &[id, tables] in &header.call_counts {
            // The constant tables are in the constants.
            match crate::call_tables::CallTable::from_id(id) {
                Some(CallTable::Sha256K | CallTable::JumpdestStep) => {}
                Some(kind) => cost.add(kind.name(), tables, ordinary),
                None => cost.add("", tables, ordinary),
            }
        }
        let pages = header.page_configs.len() as u64;
        cost.finish = cost
            .finish
            .saturating_add(pages.saturating_mul(PAGE_FINISH));
        cost
    }
}

impl Workload {
    /// The walk's part: its cycles, no table counted yet.
    pub(super) fn cycles(cycles: u64) -> Self {
        Self {
            cycles,
            ..Self::default()
        }
    }

    /// The counts of a finish's `header`, over a run of `cycles` packed as `packing`
    /// says. A run whose call tables leave the slot plan is costed as packed the ordinary
    /// way ([`super::slot_plan::leaves_slots`], which the packer asks too).
    pub(super) fn of(cycles: u64, header: &RestHeader, packing: super::SlotPacking) -> Self {
        let ordinary = super::ROUTE2_SLOT_GROUPS
            && (packing == super::SlotPacking::Ordinary || calls_leave_slots(&header.call_counts));
        Self {
            cycles,
            tables: TableCost::of(header, ordinary),
        }
    }
}

/// [`super::slot_plan::leaves_slots`] of a header's call tables, `[id, tables]` a kind in AIR
/// order.
fn calls_leave_slots(calls: &[[u64; 2]]) -> bool {
    let calls = calls.iter().filter_map(|&[id, tables]| {
        let kind = CallTable::from_id(id)?;
        Some((kind.name(), usize::try_from(tables).ok()?))
    });
    super::slot_plan::leaves_slots(calls)
}

/// What the walk's forecast keeps above its fit.
const FORECAST_MARGIN: u64 = 5 << 30;

/// Peak RSS of a block from its cycles alone, before its tables are known, every
/// table held: the mapped pool, what grows outside it with the cycles, and the
/// held tables the locked pool cannot take. Blocks of 23 to 647 M cycles.
fn cycles_hold(cycles: u64, mapped_pool: u64, locked_pool: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    let outside = cycles
        .saturating_mul(240)
        .min(5468 * MIB)
        .saturating_add(cycles.saturating_mul(49));
    let held = (3911 * MIB)
        .min(cycles.saturating_mul(160))
        .saturating_add(cycles.saturating_mul(79));
    mapped_pool
        .saturating_add(outside)
        // A short run cannot reach the margin either.
        .saturating_add(FORECAST_MARGIN.min(cycles.saturating_mul(240)))
        .saturating_add(held.saturating_sub(locked_pool))
}

/// Peak RSS of a block from every table its header states, all of them held, on
/// a host it nearly fills; 0 before the header. Phase A's end sets the peak, with
/// what the finish has touched, or level 1 does beside phase B, following its
/// program's size: the pages the first frees are given back before the second.
fn tables_hold(work: Workload, mapped_pool: u64, locked_pool: u64) -> u64 {
    if work.tables == TableCost::default() {
        return 0;
    }
    phase_a_end(work, mapped_pool, locked_pool)
        .saturating_add(TABLES_MARGIN.min(grown(work)))
        .max(level1_hold(work, mapped_pool, locked_pool))
}

/// [`tables_hold`]'s part beside phase B and in level 1, on the header's estimate of level
/// 1's instructions: 0.69 GiB a million.
fn level1_hold(work: Workload, mapped_pool: u64, locked_pool: u64) -> u64 {
    let level1 = work.tables.level1.saturating_mul(707) / 1000;
    beside_level1(work, mapped_pool, locked_pool).saturating_add(level1.saturating_mul(1 << 20))
}

/// [`level1_hold`] but level 1's program: the pool, the held columns past it, 3.3 GiB of
/// buffers and the margin.
fn beside_level1(work: Workload, mapped_pool: u64, locked_pool: u64) -> u64 {
    mapped_pool
        .saturating_add(past_pool(work, locked_pool))
        .saturating_add(buffers(work).min(3380).saturating_mul(1 << 20))
        .saturating_add(TABLES_MARGIN.min(grown(work)))
}

/// Resident bytes a row of level 1's own takes: 0.69 GiB a million instructions, each of
/// at least 1.24 rows.
const LEVEL1_ROW: u64 = 598;

/// Resident bytes charged for a row that pads level 1 up to an entry of a release's tier
/// file. Four blocks proved with and without 5.0 to 10.2 M such rows, two runs each, peaked
/// 0 to 1.2 GiB higher with them: 245 bytes a row at most, by the means. What takes it is
/// not known: that block uploaded less with the padding than without. Two blocks in slot groups,
/// padded by 31 and 59 M rows, peaked 24 GiB or more under the forecast made with it.
const PADDING_ROW: u64 = 245;

/// The memory plan's word on level 1, for the prove it priced last.
#[derive(Clone, Copy, Debug)]
pub(super) struct Level1Plan {
    /// [`beside_level1`], with its margin.
    beside: u64,
    margin: u64,
    target: u64,
    /// The host's memory: what the block must not pass ([`super::memory_limit_of`]).
    limit: u64,
}

/// `None` where no plan prices the block from its tables: two cards and ranges.
static LEVEL1_PLAN: Mutex<Option<Level1Plan>> = Mutex::new(None);

/// Sets what [`admit_level1`] holds level 1 to from now on.
pub(super) fn plan_level1(plan: Option<Level1Plan>) {
    *LEVEL1_PLAN.lock().unwrap_or_else(|e| e.into_inner()) = plan;
}

/// The prover's second forecast, of a padded level 1 before it runs: of `rows` of its own and
/// `padding` up to the tier it is proved at. The entry of a tier file is chosen from level 1's
/// rows, which the header does not state, so the forecast made there holds no padding.
///
/// It refuses only a block whose forecast, its margin left out, passes the host's memory, not
/// its target. The header charges level 1 too little on some blocks and the rest too much, and
/// the two cancel in its forecast. This one corrects the first alone: 60 M gas of KECCAK on 32
/// bytes is forecast here at 112 GiB and peaks at 97 to 101. Until the header's costs are fitted
/// again, it is a backstop for the host, and past the target it says so and lets the block be
/// proved.
pub(crate) fn admit_level1(rows: u64, padding: u64) -> Result<(), String> {
    let plan = *LEVEL1_PLAN.lock().unwrap_or_else(|e| e.into_inner());
    admit_under(plan, rows, padding)
}

/// [`admit_level1`] under `plan`.
fn admit_under(plan: Option<Level1Plan>, rows: u64, padding: u64) -> Result<(), String> {
    match plan {
        Some(plan) if padding > 0 => plan.admit(rows, padding),
        _ => Ok(()),
    }
}

impl Level1Plan {
    pub(super) fn new(
        work: Workload,
        mapped_pool: u64,
        locked_pool: u64,
        target: u64,
        limit: u64,
    ) -> Self {
        Self {
            beside: beside_level1(work, mapped_pool, locked_pool),
            margin: TABLES_MARGIN.min(grown(work)),
            target,
            limit,
        }
    }

    fn hold(self, rows: u64, padding: u64) -> u64 {
        self.beside
            .saturating_add(rows.saturating_mul(LEVEL1_ROW))
            .saturating_add(padding.saturating_mul(PADDING_ROW))
    }

    /// The line this prints for a forecast of `hold`.
    fn line(self, rows: u64, padding: u64, hold: u64) -> String {
        let g = |bytes: u64| bytes as f64 / GIB;
        format!(
            "BLOCK MEMORY PLAN: level 1 of {rows} rows padded by {padding} · forecast {:.2} GiB, \
             {:.2} without its margin · target {:.2} GiB{} · limit {:.2} GiB",
            g(hold),
            g(hold.saturating_sub(self.margin)),
            g(self.target),
            if hold > self.target { ", passed" } else { "" },
            g(self.limit),
        )
    }

    fn admit(self, rows: u64, padding: u64) -> Result<(), String> {
        let hold = self.hold(rows, padding);
        eprintln!("{}", self.line(rows, padding, hold));
        let least = hold.saturating_sub(self.margin);
        if least <= self.limit {
            return Ok(());
        }
        let g = |bytes: u64| bytes as f64 / GIB;
        Err(format!(
            "the block's memory forecast, {:.2} GiB without its margin, with level 1's {rows} rows \
             padded by {padding}, is past the host's memory, {:.2} GiB: refused",
            g(least),
            g(self.limit),
        ))
    }
}

/// What phase A leaves resident at its end, no margin: the pool, the held columns it
/// could not take and what the finish has touched.
fn phase_a_end(work: Workload, mapped_pool: u64, locked_pool: u64) -> u64 {
    let finish = work.tables.finish.saturating_add(buffers(work).min(3629));
    mapped_pool
        .saturating_add(past_pool(work, locked_pool))
        .saturating_add(finish.saturating_mul(1 << 20))
}

/// The held columns past the locked pool. Uploads and small buffers leave them all but
/// 4 GiB of it.
fn past_pool(work: Workload, locked_pool: u64) -> u64 {
    let others = (4 << 30).min((1 << 30) + grown(work));
    let held = work.tables.held.saturating_mul(1 << 20);
    held.saturating_sub(locked_pool.saturating_sub(others))
}

/// MiB a program takes beside its columns whatever its tables ([`grown`]).
fn buffers(work: Workload) -> u64 {
    768 + (grown(work) >> 20)
}

/// How far a program fills what a block does whatever its tables, in bytes: the
/// buffers in the pool and beside it, and with them the margin, are a block's from
/// 3 GiB on. An almost empty program fills little of them. They grow with its cycles,
/// to a block's at 8.4 M, or with what its tables cost, since a precompile fills tables
/// in few cycles: to a block's where the largest part of that cost is 6 GiB. Read on a
/// block of 1 M cycles and 171 BLAKE2b round tables as on the almost empty ones.
fn grown(work: Workload) -> u64 {
    let TableCost {
        held,
        level1,
        finish,
    } = work.tables;
    let largest = held.max(finish).max(level1.saturating_mul(707) / 1000);
    let by_tables = largest.saturating_sub(3072).saturating_mul(1 << 20);
    by_tables.max(work.cycles.saturating_mul(384))
}

/// What [`tables_hold`] keeps above its parts. With the host's target near what the
/// program needs, 63 of the calibration's proves, read again alone, stayed 2.9 GiB or
/// more under the forecast (the closest KZG at 15 M gas, 2.97, and BN254 multiplication
/// at 15 M gas, 3.06), and of the mixes and short blocks outside it the closest stayed
/// 1.7. A process that has proved a long block takes no more: the pool takes back the
/// room the block's arenas had. Of 22 programs proved right after one, none passed its
/// forecast: the closest block stayed 2.6 GiB under it, an almost empty one 1.0. With a
/// target far above the need a block keeps freed pages, and can take what is forecast
/// and a little more.
const TABLES_MARGIN: u64 = 3 << 30;

/// Whether the host has room for an argue tree the card declined, of `bytes`
/// at its peak: the resident set and the tree stay under the memory target,
/// after a purge if they do not at first. Called before the tree allocates,
/// in a prove the memory plan covers and in its levels.
pub(super) fn admit_host_tree(bytes: u64) -> Result<(), &'static str> {
    // The tree is ordinary memory, which the pool never serves: the pool's
    // unused part is as resident as the rest.
    admit_tree(
        bytes,
        super::memory_target_bytes(),
        crate::alloc_purge::raw_resident_bytes,
        || {
            crate::alloc_purge::purge_now();
        },
    )
}

/// Why a tree is refused, as the block's error says it; the line on stderr
/// has the bytes and the target.
const HOST_TREE_REFUSED: &str = "an argue tree the card declined would pass the host's memory \
                                 target (LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB) if built on the host";

/// [`admit_host_tree`] on readings given. A host whose resident set cannot be
/// read admits, as the walk's check does.
fn admit_tree(
    bytes: u64,
    target: u64,
    resident: impl Fn() -> Option<u64>,
    purge: impl FnOnce(),
) -> Result<(), &'static str> {
    let fits = || resident().is_none_or(|now| now.saturating_add(bytes) <= target);
    if fits() {
        return Ok(());
    }
    purge();
    if fits() {
        return Ok(());
    }
    eprintln!(
        "BLOCK MEMORY REFUSAL: an argue tree the card declined takes about {:.2} GiB on the host, past \
         the target {:.2} GiB",
        bytes as f64 / GIB,
        target as f64 / GIB,
    );
    Err(HOST_TREE_REFUSED)
}

/// ★ A tree is admitted while it fits, or once a purge makes room; else it is
/// refused, on the raw resident set and the exact byte.
#[test]
fn a_host_tree_is_admitted_only_under_the_target() {
    let gib = 1u64 << 30;
    let now = std::cell::Cell::new(82 * gib);
    let purges = std::cell::Cell::new(0);
    let admit = |bytes, freed: u64| {
        admit_tree(
            bytes,
            110 * gib,
            || Some(now.get()),
            || {
                purges.set(purges.get() + 1);
                now.set(now.get() - freed);
            },
        )
    };
    assert!(admit(28 * gib, 0).is_ok());
    assert_eq!(purges.get(), 0, "it fits as it is");
    let why = admit(28 * gib + 1, 0).unwrap_err();
    assert!(why.contains("the host's memory target"), "{why}");
    assert_eq!(purges.get(), 1);
    assert!(admit(30 * gib, 2 * gib).is_ok(), "the purge made room");
    assert!(admit_tree(u64::MAX, 1, || None, || panic!("no reading, no purge")).is_ok());
}

/// Peak RSS for the one-card streamed production block and its levels. The
/// Peak measurements of the two anchor blocks and the mainnet timing suite
/// give a pageable peak fit of 4 GiB + 74 bytes per guest cycle at a 30 GiB
/// pool. Keep 2 GiB above the fit and allow for more pageable uploads when
/// the locked pool is smaller. The cycles alone read too low on a block whose
/// tables make a large level 1 program: the plan takes the larger of this fit and
/// [`tables_hold`], or [`cycles_hold`] before the tables are known.
#[derive(Clone, Copy, Debug)]
pub(super) struct MemoryPlan {
    pub(super) hold: u64,
    pub(super) full_regen: u64,
    pub(super) regen_workspace: u64,
    pub(super) drop_bytes: u64,
    /// Whether the block may be brought under its target by dropping tables ([`Self::held`]).
    regenerates: bool,
}

impl MemoryPlan {
    pub(super) fn new(
        work: Workload,
        mapped_pool: u64,
        locked_pool: u64,
        observed: u64,
        regen_workspace: u64,
        target: u64,
    ) -> Self {
        let gib = 1u64 << 30;
        let cycles = work.cycles;
        let pageable_spill =
            ((16 * gib).saturating_sub(locked_pool) + (12 * gib).saturating_sub(locked_pool)) / 2;
        // A short execution cannot fill the whole pool or the finish gate.
        // Reach the intercept before the smallest block in the calibration.
        let fixed_pageable = 2 * gib + cycles.saturating_mul(96).min(4 * gib);
        let pageable_spill = pageable_spill.min(cycles.saturating_mul(160));
        // A smaller pool still holds the median block's working buffers, but
        // the large anchor put another 9.5 GiB outside a 16 GiB pool. Charge
        // the larger working set as the workload grows, up to the pool
        // capacity lost against the 30 GiB calibration runs.
        let displaced_pool = (30 * gib)
            .saturating_sub(locked_pool)
            .min(cycles.saturating_sub(128 << 20).saturating_mul(96));
        // The 318-million-cycle KZG and pairing benchmark had a higher
        // pageable peak than the original fit. Increase the allowance above
        // 256 Mi cycles, outside both memory-matrix anchors.
        let large_workload = cycles.saturating_sub(256 << 20).saturating_mul(96);
        // The pool is prefaulted before registration. Pieces the driver
        // refuses can stay resident even though they cannot serve DMA.
        let fixed = mapped_pool
            .saturating_add(fixed_pageable + pageable_spill + displaced_pool)
            .saturating_add(large_workload);
        let modeled_hold = fixed.saturating_add(cycles.saturating_mul(74)).max(
            if work.tables == TableCost::default() {
                cycles_hold(cycles, mapped_pool, locked_pool)
            } else {
                tables_hold(work, mapped_pool, locked_pool)
            },
        );
        // With its tables still to build, a block passes the peak it has: the
        // pages an earlier block of the process left are not all its to reuse.
        let to_come = if work.tables == TableCost::default() {
            0
        } else {
            // Almost empty programs took 1 GiB at most past the peak read here.
            TABLES_MARGIN.min(gib + grown(work))
        };
        let hold = modeled_hold.max(observed.saturating_add(to_come));
        // Give at most 42 bytes/cycle of credit for dropping pageable packed
        // columns. Phase A inputs, non-replayable traces, host commitments,
        // retained tops and recursion are still present in this forecast.
        let reducible = cycles.saturating_mul(42);
        let phase_a_floor = fixed.saturating_add(cycles.saturating_mul(36));
        let full_regen = modeled_hold
            .saturating_sub(reducible)
            .saturating_add(regen_workspace)
            .max(phase_a_floor)
            .max(observed);
        let drop_bytes = if hold > target && full_regen <= target {
            modeled_hold
                .saturating_add(regen_workspace)
                .saturating_sub(target)
        } else {
            0
        };
        Self {
            hold,
            full_regen,
            regen_workspace,
            drop_bytes,
            regenerates: true,
        }
    }

    /// The same forecasts for a prove that drops nothing ([`regen_off`]): its floor is what it
    /// holds.
    pub(super) fn held(self) -> Self {
        Self {
            drop_bytes: 0,
            regenerates: false,
            ..self
        }
    }

    pub(super) fn floor(self) -> u64 {
        if self.regenerates {
            self.hold.min(self.full_regen)
        } else {
            self.hold
        }
    }

    pub(super) fn check_target(self, target: u64) -> Result<(), Error> {
        if self.floor() <= target {
            return Ok(());
        }
        if !self.regenerates {
            let host = multilinear::pinned::host_memory_bytes().map_or_else(
                || "unread".to_string(),
                |bytes| format!("{:.2} GiB", bytes as f64 / GIB),
            );
            return Err(Error::Prover(format!(
                "the block's memory forecast, {:.2} GiB, is past the host's target, {:.2} GiB \
                 (host memory {host}), and {REGEN_OFF_UNDER_SLOTS}: refused",
                self.hold as f64 / GIB,
                target as f64 / GIB,
            )));
        }
        Err(Error::Prover(format!(
            "block memory target {:.2} GiB is below the estimated floor {:.2} GiB (full regeneration {:.2} GiB)",
            target as f64 / GIB,
            self.floor() as f64 / GIB,
            self.full_regen as f64 / GIB,
        )))
    }
}

/// Proves on one card, each in a process of its own on the smallest host its forecast
/// admitted it to when it was read, or one near it: what was proved, whether the costs
/// were fitted to it, cycles in units of 0.1 M, the tables the header stated, its page
/// tables, the pool in GiB, and the readings: the process's high-water mark and the held
/// columns in GiB, level 1's program in M instructions, and the resident set at phase
/// A's end in GiB. Read with the pool's room given back between arenas.
#[cfg(test)]
#[allow(clippy::type_complexity)]
const PROVES: [(&str, bool, u64, &str, u64, u64, f64, f64, f64, f64); 40] = [
    (
        "mainnet 26676352",
        true,
        1438,
        "ARITH256 1, ARITH256_DIV 1, BN254 1, BRANCH 5, BSWAP64 2, BYTEWISE 5, COPY_W 3, CPU 69, CPU32 1, DVRM 1, ECDAS 3, ECDAS_BN254 1, ECREC_W 1, EQ 5, FP254 1, FP2_254 1, JUMPDEST 1, KECCAK_RND 54, KECCAK_W 2, LT 5, MEMW_R 2, MEMW_W 5, MEM_LOAD2W 1, MEM_LOAD8 15, MEM_LOADW 3, MEM_STORE2W 1, MEM_STORE8 11, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 5",
        177,
        12,
        27.6,
        12.23,
        18.72,
        19.7,
    ),
    (
        "mainnet 26682213",
        true,
        1887,
        "ARITH256 1, ARITH256_DIV 1, BN254 1, BRANCH 6, BSWAP64 6, BYTEWISE 6, COPY_W 2, CPU 90, CPU32 1, DVRM 1, ECDAS 2, ECDAS_BN254 1, ECREC_W 1, EQ 6, FP254 1, FP2_254 1, JUMPDEST 1, KECCAK_RND 146, KECCAK_W 4, LT 6, MEMW_R 3, MEMW_W 4, MEM_LOAD2W 1, MEM_LOAD8 18, MEM_LOADW 4, MEM_STORE2W 1, MEM_STORE8 14, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 6",
        136,
        15,
        41.8,
        15.20,
        35.57,
        22.0,
    ),
    (
        "mainnet 26691670",
        true,
        2716,
        "ARITH256 1, ARITH256_DIV 1, BN254 1, BRANCH 9, BSWAP64 8, BYTEWISE 7, COPY_W 2, CPU 130, CPU32 1, DVRM 1, ECDAS 2, ECDAS_BN254 1, ECREC_W 1, EQ 9, FP254 1, FP2_254 1, JUMPDEST 1, KECCAK_RND 190, KECCAK_W 4, LT 7, MEMW_R 3, MEMW_W 4, MEM_LOAD2W 1, MEM_LOAD8 28, MEM_LOADW 6, MEM_STORE2W 1, MEM_STORE8 23, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 8",
        110,
        19,
        56.5,
        21.34,
        47.69,
        29.1,
    ),
    (
        "mainnet 26617683",
        true,
        471,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 84, BN254 1, BRANCH 2, BSWAP64 1, BYTEWISE 2, COPY_W 2, CPU 23, CPU32 1, DVRM 1, ECDAS 2, ECDAS_BN254 1, ECREC_W 1, EQ 2, FP254 1, FP2_254 1, JUMPDEST 1, KECCAK_RND 27, KECCAK_W 1, LT 2, MEMW_R 1, MEMW_W 3, MEM_LOAD2W 1, MEM_LOAD8 5, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 3, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 2",
        128,
        15,
        43.3,
        20.29,
        27.34,
        43.3,
    ),
    (
        "mainnet 26617684",
        true,
        681,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 38, BRANCH 3, BSWAP64 1, BYTEWISE 3, COPY_W 2, CPU 33, CPU32 1, DVRM 1, ECDAS 2, ECREC_W 1, EQ 3, JUMPDEST 1, KECCAK_RND 30, KECCAK_W 1, LT 3, MEMW_R 1, MEMW_W 3, MEM_LOAD2W 1, MEM_LOAD8 7, MEM_LOADW 2, MEM_STORE2W 1, MEM_STORE8 5, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 3",
        134,
        13,
        33.7,
        13.14,
        18.2,
        29.6,
    ),
    (
        "mainnet 26617688",
        true,
        241,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 183, BRANCH 1, BSWAP64 1, BYTEWISE 1, COPY_W 1, CPU 12, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 12, KECCAK_W 1, LT 1, MEMW_R 1, MEMW_W 2, MEM_LOAD2W 1, MEM_LOAD8 3, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 2, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        99,
        22,
        70.7,
        36.71,
        46.16,
        69.5,
    ),
    (
        "mainnet 26617685",
        true,
        304,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 122, BRANCH 2, BSWAP64 1, BYTEWISE 2, COPY_W 2, CPU 15, CPU32 1, DVRM 1, ECDAS 2, ECREC_W 1, EQ 2, JUMPDEST 1, KECCAK_RND 18, KECCAK_W 1, LT 1, MEMW_R 1, MEMW_W 2, MEM_LOAD2W 1, MEM_LOAD8 3, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 2, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 2",
        108,
        18,
        50.8,
        25.94,
        33.53,
        50.8,
    ),
    (
        "mainnet 26617687",
        true,
        283,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 61, BRANCH 2, BSWAP64 1, BYTEWISE 2, COPY_W 1, CPU 14, CPU32 1, DVRM 1, ECDAS 2, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 17, KECCAK_W 1, LT 1, MEMW_R 1, MEMW_W 2, MEM_LOAD2W 1, MEM_LOAD8 3, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 2, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 2",
        107,
        14,
        37.2,
        14.33,
        19.32,
        33.4,
    ),
    (
        "mainnet 26617689",
        true,
        398,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 122, BRANCH 2, BSWAP64 1, BYTEWISE 2, COPY_W 2, CPU 19, CPU32 1, DVRM 1, ECDAS 2, ECREC_W 1, EQ 2, JUMPDEST 1, KECCAK_RND 21, KECCAK_W 1, LT 2, MEMW_R 1, MEMW_W 2, MEM_LOAD2W 1, MEM_LOAD8 4, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 3, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 2",
        116,
        18,
        52.6,
        26.8,
        34.32,
        52.6,
    ),
    (
        "mainnet 26617690",
        true,
        754,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 122, BN254 1, BRANCH 3, BSWAP64 1, BYTEWISE 3, COPY_W 2, CPU 36, CPU32 1, DVRM 1, ECDAS 2, ECDAS_BN254 1, ECREC_W 1, EQ 3, FP254 1, FP2_254 1, JUMPDEST 1, KECCAK_RND 23, KECCAK_W 1, LT 3, MEMW_R 1, MEMW_W 3, MEM_LOAD2W 1, MEM_LOAD8 8, MEM_LOADW 2, MEM_STORE2W 1, MEM_STORE8 6, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 3",
        123,
        19,
        55.0,
        29.47,
        36.95,
        55.0,
    ),
    (
        "blspair, 60 M gas",
        true,
        1783,
        "BRANCH 3, BSWAP64 1, BYTEWISE 1, COPY_W 21, CPU 85, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 3, FP2_381 59, FP381 5, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 2, MEMW_R 34, MEMW_W 294, MEM_LOAD2W 1, MEM_LOAD8 3, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 3, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 2",
        80,
        23,
        76.2,
        46.14,
        38.84,
        76.2,
    ),
    (
        "blsg2msm, 60 M gas",
        true,
        1804,
        "BRANCH 7, BSWAP64 1, BYTEWISE 2, COPY_W 66, CPU 86, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 6, FP2_381 41, FP381 1, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 2, MEMW_R 27, MEMW_W 246, MEM_LOAD2W 1, MEM_LOAD8 2, MEM_LOADW 2, MEM_STORE2W 1, MEM_STORE8 2, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        74,
        23,
        75.4,
        43.20,
        38.59,
        75.3,
    ),
    (
        "keccak4k, 30 M gas",
        true,
        84,
        "BRANCH 1, BSWAP64 1, BYTEWISE 1, COPY_W 1, CPU 4, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 421, KECCAK_W 9, LT 1, MEMW_R 1, MEMW_W 10, MEM_LOAD2W 1, MEM_LOAD8 1, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 1, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        66,
        21,
        68.1,
        2.97,
        66.85,
        27.9,
    ),
    (
        "ecrecover, 60 M gas",
        true,
        283,
        "BRANCH 1, BSWAP64 1, BYTEWISE 1, COPY_W 1, CPU 14, CPU32 1, DVRM 1, ECDAS 121, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 1, MEMW_R 1, MEMW_W 1, MEM_LOAD2W 1, MEM_LOAD8 3, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 3, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        65,
        14,
        42.1,
        11.72,
        12.94,
        42.1,
    ),
    (
        "bnpair, 30 M gas",
        true,
        1667,
        "BRANCH 1, BSWAP64 1, BYTEWISE 1, COPY_W 17, CPU 80, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 1, FP254 1, FP2_254 36, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 1, MEMW_R 19, MEMW_W 124, MEM_LOAD2W 1, MEM_LOAD8 13, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 13, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        68,
        16,
        44.3,
        26.55,
        24.43,
        44.3,
    ),
    (
        "mcopy, 60 M gas",
        true,
        461,
        "BRANCH 4, BSWAP64 1, BYTEWISE 1, COPY_W 74, CPU 22, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 3, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 3, MEMW_R 4, MEMW_W 74, MEM_LOAD2W 1, MEM_LOAD8 2, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 2, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 2",
        66,
        13,
        36.9,
        14.60,
        16.63,
        36.9,
    ),
    (
        "loop: div2",
        true,
        2506,
        "BRANCH 15, BYTEWISE 15, COPY_W 1, CPU 120, CPU32 1, DVRM 30, EQ 15, LT 30, MEMW_R 1, MEMW_W 1, MEM_STORE8 1, MUL 60",
        2,
        18,
        47.5,
        20.20,
        41.50,
        44.5,
    ),
    (
        "sha256, 15 M gas",
        true,
        828,
        "BRANCH 3, BSWAP64 1, BYTEWISE 4, COPY_W 2, CPU 40, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 2, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 3, MEMW_R 1, MEMW_W 3, MEM_LOAD2W 1, MEM_LOAD8 8, MEM_LOADW 2, MEM_STORE2W 1, MEM_STORE8 7, MEM_STOREW 1, MUL 1, SHA256 2, SHA256_ROUND 68, SHA256_SCHEDULE 51, SHIFT 3",
        65,
        14,
        34.2,
        8.44,
        36.80,
        24.3,
    ),
    (
        "bnadd, 60 M gas",
        true,
        4278,
        "BRANCH 9, BSWAP64 2, BYTEWISE 42, COPY_W 5, CPU 204, CPU32 3, DVRM 1, ECDAS 1, ECREC_W 1, EQ 7, FP254 15, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 7, MEMW_R 14, MEMW_W 27, MEM_LOAD2W 3, MEM_LOAD8 37, MEM_LOADW 4, MEM_STORE2W 4, MEM_STORE8 28, MEM_STOREW 2, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 28",
        65,
        22,
        56.8,
        35.32,
        33.39,
        46.1,
    ),
    (
        "loop: lb",
        true,
        2506,
        "BRANCH 15, BYTEWISE 15, COPY_W 1, CPU 120, CPU32 1, EQ 15, MEMW_R 1, MEMW_W 1, MEM_LOADW 30, MEM_STORE8 1, MEM_STOREW 15",
        2,
        14,
        30.4,
        18.02,
        21.34,
        23.2,
    ),
    (
        "mulmod, 60 M gas",
        true,
        5107,
        "ARITH256 6, BRANCH 15, BSWAP64 1, BYTEWISE 8, COPY_W 1, CPU 244, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 5, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 12, MEMW_R 6, MEMW_W 16, MEM_LOAD2W 1, MEM_LOAD8 75, MEM_LOADW 6, MEM_STORE2W 1, MEM_STORE8 63, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 10",
        63,
        26,
        60.5,
        39.28,
        33.78,
        47.2,
    ),
    (
        "mainnet 26622169",
        false,
        2391,
        "ARITH256 1, ARITH256_DIV 1, BRANCH 6, BSWAP64 9, BYTEWISE 5, COPY_W 3, CPU 114, CPU32 1, DVRM 1, ECDAS 3, ECREC_W 1, EQ 5, JUMPDEST 1, KECCAK_RND 23, KECCAK_W 1, LT 9, MEMW_R 3, MEMW_W 4, MEM_LOAD2W 2, MEM_LOAD8 22, MEM_LOADW 4, MEM_STORE2W 1, MEM_STORE8 18, MEM_STOREW 1, MUL 7, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 6",
        120,
        14,
        34.4,
        18.95,
        22.56,
        28.0,
    ),
    (
        "mainnet 26617686",
        false,
        377,
        "ARITH256 1, ARITH256_DIV 1, BLAKE2B 1, BLAKE2B_ROUND 122, BN254 1, BRANCH 2, BSWAP64 1, BYTEWISE 2, COPY_W 2, CPU 18, CPU32 1, DVRM 1, ECDAS 2, ECDAS_BN254 1, EQ 2, FP254 1, FP2_254 1, JUMPDEST 1, KECCAK_RND 19, LT 2, MEMW_R 1, MEMW_W 3, MEM_LOAD2W 1, MEM_LOAD8 4, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 3, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 2",
        111,
        18,
        52.5,
        26.79,
        34.53,
        52.3,
    ),
    (
        "mainnet 26692015",
        false,
        3272,
        "ARITH256 1, ARITH256_DIV 1, BRANCH 11, BSWAP64 11, BYTEWISE 8, COPY_W 1, CPU 156, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 10, JUMPDEST 1, KECCAK_RND 244, KECCAK_W 6, LT 8, MEMW_R 4, MEMW_W 3, MEM_LOAD2W 1, MEM_LOAD8 34, MEM_LOADW 7, MEM_STORE2W 1, MEM_STORE8 29, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 9",
        67,
        22,
        64.3,
        25.32,
        59.58,
        32.8,
    ),
    (
        "loop: divld",
        false,
        2401,
        "BRANCH 10, COPY_W 1, CPU 115, CPU32 10, DVRM 10, EQ 10, LT 10, MEMW_R 29, MEMW_W 1, MEM_LOAD8 10, MEM_LOADW 10, MEM_STORE8 10, MEM_STOREW 10, MUL 29",
        2,
        17,
        44.3,
        21.26,
        33.89,
        41.6,
    ),
    (
        "loop: low",
        false,
        126,
        "BRANCH 1, BYTEWISE 1, COPY_W 1, CPU 6, CPU32 2, DVRM 1, EQ 1, LT 2, MEMW_R 4, MEMW_W 1, MEM_LOADW 1, MEM_STORE8 1, MEM_STOREW 1, MUL 3, SHIFT 1",
        2,
        6,
        9.8,
        1.42,
        2.71,
        9.8,
    ),
    (
        "loop: mixed",
        false,
        1510,
        "BRANCH 5, BYTEWISE 5, COPY_W 1, CPU 72, CPU32 13, DVRM 9, EQ 5, LT 13, MEMW_R 38, MEMW_W 1, MEM_LOADW 5, MEM_STORE8 5, MEM_STOREW 5, MUL 26, SHIFT 5",
        2,
        15,
        35.1,
        14.30,
        30.80,
        32.6,
    ),
    (
        "loop: r2low",
        false,
        304,
        "BRANCH 2, COPY_W 1, CPU 15, CPU32 2, DVRM 2, EQ 2, LT 2, MEMW_R 5, MEMW_W 1, MEM_LOADW 2, MEM_STORE8 2, MUL 5",
        2,
        7,
        12.5,
        2.98,
        4.58,
        12.4,
    ),
    (
        "loop: r2mix",
        false,
        3303,
        "BRANCH 12, COPY_W 1, CPU 158, CPU32 12, EQ 12, LT 12, MEMW_R 34, MEMW_W 1, MEM_LOADW 12, MEM_STORE8 1, MEM_STOREW 12, MUL 12, SHIFT 12",
        2,
        18,
        46.0,
        26.32,
        32.12,
        42.1,
    ),
    (
        "loop: word",
        false,
        2055,
        "BRANCH 11, COPY_W 1, CPU 98, CPU32 34, EQ 9, LT 9, MEMW_R 101, MEMW_W 1, MEM_LOAD8 9, MEM_STORE8 1, MUL 9, SHIFT 9",
        2,
        19,
        53.0,
        23.24,
        49.44,
        44.4,
    ),
    (
        "exp + keccak4k + bnpair + ecrecover, 60 M gas",
        false,
        3188,
        "BRANCH 3, BSWAP64 1, BYTEWISE 9, COPY_W 9, CPU 152, CPU32 3, DVRM 1, ECDAS 31, ECREC_W 1, EQ 4, FP254 1, FP2_254 18, JUMPDEST 1, KECCAK_RND 211, KECCAK_W 5, LT 16, MEMW_R 15, MEMW_W 67, MEM_LOAD2W 1, MEM_LOAD8 9, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 8, MEM_STOREW 1, MUL 30, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 6",
        67,
        26,
        79.0,
        31.38,
        68.49,
        52.3,
    ),
    (
        "sdiv + ecrecover + bnmul + blsadd, 60 M gas",
        false,
        2422,
        "BN254 1, BRANCH 8, BSWAP64 1, BYTEWISE 16, COPY_W 6, CPU 116, CPU32 1, DVRM 1, ECDAS 31, ECDAS_BN254 8, ECREC_W 1, EQ 5, FP254 1, FP381 3, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 7, MEMW_R 3, MEMW_W 11, MEM_LOAD2W 1, MEM_LOAD8 23, MEM_LOADW 4, MEM_STORE2W 1, MEM_STORE8 22, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 8",
        65,
        14,
        40.4,
        21.96,
        19.60,
        35.9,
    ),
    (
        "blsg2msm + div + identity + modexp256, 60 M gas",
        false,
        2653,
        "ARITH256_DIV 3, ARITH256_WIDE 4, BRANCH 10, BSWAP64 1, BYTEWISE 6, COPY_W 31, CPU 127, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 6, FP2_381 11, FP381 1, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 7, MEMW_R 14, MEMW_W 96, MEM_LOAD2W 1, MEM_LOAD8 24, MEM_LOADW 3, MEM_STORE2W 1, MEM_STORE8 22, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 8",
        68,
        18,
        50.8,
        31.47,
        28.20,
        45.9,
    ),
    (
        "blsmsm + mulmod + keccak4k + mcopy, 60 M gas",
        false,
        2286,
        "ARITH256 2, BRANCH 6, BSWAP64 1, BYTEWISE 5, COPY_W 29, CPU 109, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 3, FP381 23, JUMPDEST 1, KECCAK_RND 211, KECCAK_W 5, LT 4, MEMW_R 15, MEMW_W 87, MEM_LOAD2W 1, MEM_LOAD8 26, MEM_LOADW 2, MEM_STORE2W 1, MEM_STORE8 21, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 3",
        68,
        22,
        68.4,
        28.53,
        57.98,
        47.6,
    ),
    (
        "keccak4k + ecrecover + mcopy, 45 M gas",
        false,
        231,
        "BRANCH 2, BSWAP64 1, BYTEWISE 1, COPY_W 19, CPU 11, CPU32 1, DVRM 1, ECDAS 31, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 211, KECCAK_W 5, LT 1, MEMW_R 1, MEMW_W 24, MEM_LOAD2W 1, MEM_LOAD8 2, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 2, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        66,
        14,
        46.9,
        8.24,
        40.10,
        28.0,
    ),
    (
        "kzg + bnadd + keccak32 + bnmul, 60 M gas",
        false,
        1856,
        "BN254 1, BRANCH 5, BSWAP64 3, BYTEWISE 13, COPY_W 3, CPU 89, CPU32 1, DVRM 1, ECDAS 1, ECDAS_BN254 8, ECREC_W 1, EQ 5, FP254 4, FP381 1, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 4, MEMW_R 5, MEMW_W 8, MEM_LOAD2W 1, MEM_LOAD8 18, MEM_LOADW 3, MEM_STORE2W 2, MEM_STORE8 13, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 9",
        65,
        12,
        27.2,
        15.32,
        14.63,
        24.4,
    ),
    (
        "keccak4k, 15 M gas",
        true,
        41,
        "BRANCH 1, BSWAP64 1, BYTEWISE 1, COPY_W 1, CPU 2, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 211, KECCAK_W 5, LT 1, MEMW_R 1, MEMW_W 5, MEM_LOAD2W 1, MEM_LOAD8 1, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 1, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        65,
        13,
        37.7,
        1.68,
        34.92,
        17.9,
    ),
    (
        "blake2f of 65,535 rounds, 45 M gas",
        false,
        10,
        "BLAKE2B 1, BLAKE2B_ROUND 171, BRANCH 1, BSWAP64 1, BYTEWISE 1, COPY_W 1, CPU 1, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 1, MEMW_R 1, MEMW_W 1, MEM_LOAD2W 1, MEM_LOAD8 1, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 1, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 1",
        65,
        22,
        71.6,
        36.22,
        39.92,
        61.6,
    ),
    (
        "blake2f of 12 rounds, 15 M gas",
        false,
        1163,
        "BLAKE2B 2, BLAKE2B_ROUND 5, BRANCH 4, BSWAP64 1, BYTEWISE 4, COPY_W 4, CPU 56, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 3, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 4, MEMW_R 1, MEMW_W 6, MEM_LOAD2W 2, MEM_LOAD8 12, MEM_LOADW 2, MEM_STORE2W 2, MEM_STORE8 10, MEM_STOREW 1, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 3",
        64,
        20,
        28.0,
        10.78,
        9.74,
        26.9,
    ),
    (
        "blake2f of 12 rounds, 30 M gas",
        false,
        2317,
        "BLAKE2B 4, BLAKE2B_ROUND 10, BRANCH 8, BSWAP64 2, BYTEWISE 8, COPY_W 8, CPU 111, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 6, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 7, MEMW_R 2, MEMW_W 11, MEM_LOAD2W 3, MEM_LOAD8 24, MEM_LOADW 4, MEM_STORE2W 3, MEM_STORE8 20, MEM_STOREW 2, MUL 1, SHA256 1, SHA256_ROUND 1, SHA256_SCHEDULE 1, SHIFT 6",
        65,
        23,
        37.5,
        21.11,
        18.77,
        34.2,
    ),
];

/// [`PROVES`]' tables as their cost.
#[cfg(test)]
fn cost_of(tables: &str, pages: u64) -> TableCost {
    let mut cost = TableCost::default();
    for table in tables.split(", ") {
        let (kind, tables) = table.split_once(' ').expect("a kind and its count");
        cost.add(kind, tables.parse().expect("a count"), false);
    }
    cost.finish += pages * PAGE_FINISH;
    cost
}

/// ★ Each prove's forecast is above its peak and not far above, whether or not the
/// costs were fitted to it, and so are its held columns, level 1's program and what
/// the finish has touched by phase A's end. The finish outweighs level 1 in few proves,
/// so its mean over all of them is held too: a finish cost halved or doubled moves it
/// for every kind that has weight in these proves. A change of those costs has to
/// read phase A again, and state the new mean.
#[test]
fn the_costs_match_every_measured_prove() {
    let gib = 1u64 << 30;
    let (mut outside, mut finishes) = (0, 0.0);
    for (name, fitted, cycles, tables, pages, pool, peak, held, level1, phase_a) in PROVES {
        let cost = cost_of(tables, pages);
        let work = Workload {
            cycles: cycles * 100_000,
            tables: cost,
        };
        let over = tables_hold(work, pool * gib, pool * gib) as f64 / GIB - peak;
        assert!(
            (1.5..17.5).contains(&over),
            "{name}: {over:.1} over the peak"
        );
        let over = phase_a_end(work, pool * gib, pool * gib) as f64 / GIB - phase_a;
        finishes += over;
        assert!((-0.2..15.5).contains(&over), "{name}: the finish {over:.1}");
        // The fit never reads under a prove it was fitted to.
        let least = if fitted { -0.05 } else { -1.0 };
        let over = cost.held as f64 / 1024.0 - held;
        assert!((least..5.5).contains(&over), "{name}: held {over:.1}");
        let over = cost.level1 as f64 / 1000.0 - level1;
        assert!((least..5.5).contains(&over), "{name}: level 1 {over:.1}");
        outside += usize::from(!fitted);
    }
    let mean = finishes / PROVES.len() as f64;
    assert!(
        (5.12..5.23).contains(&mean),
        "the finish {mean:.3} on average"
    );
    assert!(
        outside >= 15,
        "{outside} proves the costs were not fitted to"
    );
}

/// ★ What a host admits and refuses, at its own pool and target: blocks that fit it,
/// and one that takes 79.6 GiB on a host with 72 though its cycles alone pass.
#[test]
fn a_host_admits_the_blocks_that_fit_it() {
    let gib = 1u64 << 30;
    let plan = |name: &str, limit: u64, alone: bool| {
        let prove = PROVES.iter().find(|prove| prove.0 == name).expect("proved");
        let tables = if alone {
            TableCost::default()
        } else {
            cost_of(prove.3, prove.4)
        };
        let work = Workload {
            cycles: prove.2 * 100_000,
            tables,
        };
        let pool = limit / 4 * gib;
        let target = (limit - 10) * gib;
        MemoryPlan::new(work, pool, pool, 0, 0, target)
            .held()
            .check_target(target)
    };
    // 26676352 has 0.3 GiB to spare at 48: charging again a first table the fit
    // covers ([`FIRST_HELD`]) would refuse it.
    for (name, limit) in [
        ("mainnet 26676352", 48),
        ("mainnet 26682213", 64),
        ("mainnet 26691670", 80),
        ("mainnet 26622169", 58),
        ("blspair, 60 M gas", 96),
        ("blsg2msm, 60 M gas", 96),
    ] {
        plan(name, limit, false).unwrap_or_else(|why| panic!("{name} at {limit}: {why:?}"));
    }
    for name in ["blspair, 60 M gas", "blsg2msm, 60 M gas"] {
        plan(name, 72, true).expect("its cycles alone pass");
        let why = format!("{:?}", plan(name, 72, false).unwrap_err());
        assert!(why.contains("is past the host's target"), "{why}");
    }
}

/// ★ Proves right after a long mainnet block in the same process stay under their
/// forecast, as in a process of their own: the pool has its room back. The host's
/// limit and the process's high-water mark in GiB, each at or near the smallest host that
/// admits it.
#[test]
fn a_resident_process_stays_under_its_forecast() {
    let gib = 1u64 << 30;
    for (name, limit, peak) in [
        ("mainnet 26676352", 48, 27.7),
        ("mainnet 26682213", 63, 41.9),
        ("mainnet 26691670", 80, 56.4),
        ("mainnet 26692015", 90, 64.6),
        ("mainnet 26617683", 63, 43.2),
        ("mainnet 26617684", 52, 30.5),
        ("mainnet 26617685", 73, 51.2),
        ("mainnet 26617686", 74, 52.8),
        ("mainnet 26617687", 58, 37.2),
        ("mainnet 26617688", 92, 71.3),
        ("mainnet 26617689", 74, 53.2),
        ("mainnet 26617690", 79, 55.5),
        ("blspair, 60 M gas", 94, 75.3),
        ("blsg2msm, 60 M gas", 94, 73.9),
        ("bnpair, 30 M gas", 64, 44.7),
        ("ecrecover, 60 M gas", 58, 41.1),
        ("mcopy, 60 M gas", 55, 36.8),
        ("keccak4k + ecrecover + mcopy, 45 M gas", 59, 46.0),
        ("keccak4k, 15 M gas", 54, 38.7),
        ("blake2f of 65,535 rounds, 45 M gas", 85, 63.2),
    ] {
        let prove = PROVES.iter().find(|prove| prove.0 == name).expect(name);
        let pool = limit / 4 * gib;
        let work = Workload {
            cycles: prove.2 * 100_000,
            tables: cost_of(prove.3, prove.4),
        };
        let forecast = tables_hold(work, pool, pool);
        assert!(forecast <= (limit - 10) * gib, "{name}: admitted");
        let under = forecast as f64 / GIB - peak;
        assert!(under > 2.4, "{name}: {under:.1} under the forecast");
    }
}

/// ★ An almost empty program is admitted on a small host and stays under its forecast
/// there: a mainnet block of 0.3 M cycles, and loops of 2 and 10 M. From 8.4 M cycles
/// on a program is charged the whole of the fixed part.
#[test]
fn an_almost_empty_program_is_admitted_on_a_small_host() {
    let gib = 1u64 << 30;
    let cost = |held, level1, finish| TableCost {
        held,
        level1,
        finish,
    };
    // Their headers' tables, as the plan's line gives them.
    let block = cost(1192, 3597, 1688);
    for (cycles, tables, limit, peak) in [
        // The third in one process; 6.0 alone.
        (1 << 20, block, 18, 6.3),
        (2 << 20, cost(581, 982, 394), 17, 5.2),
        (10 << 20, cost(1349, 1876, 630), 23, 7.1),
    ] {
        let (pool, target) = (limit / 4 * gib, (limit - 10) * gib);
        let work = Workload { cycles, tables };
        let plan = MemoryPlan::new(work, pool, pool, 0, 0, target).held();
        plan.check_target(target)
            .unwrap_or_else(|why| panic!("{cycles} cycles at {limit}: {why:?}"));
        let over = plan.hold as f64 / GIB - peak;
        assert!(over > 1.0, "{cycles} cycles: {over:.1} over the peak");
    }
    let hold = |cycles| {
        let tables = block;
        tables_hold(Workload { cycles, tables }, 16 * gib, 16 * gib)
    };
    assert_eq!(hold(8_400_000), hold(600_000_000));
    assert!(hold(4_000_000) < hold(8_400_000));
    // Not so a short program whose tables are a block's: 1 M cycles, 171 round tables.
    let name = "blake2f of 65,535 rounds, 45 M gas";
    let prove = PROVES.iter().find(|prove| prove.0 == name).expect("proved");
    let tables = cost_of(prove.3, prove.4);
    let hold = |cycles| tables_hold(Workload { cycles, tables }, 22 * gib, 22 * gib);
    assert_eq!(hold(prove.2 * 100_000), hold(600_000_000));
}

/// ★ SHA-256 over long inputs, 8 and 12 M gas of 4 KB hashes with a 30 GiB pool:
/// level 1's program is as priced, and the forecast is above the peak, by up to
/// 25 GiB: such a program takes less memory an instruction than the others.
#[test]
fn long_sha256_is_priced_above_its_peak() {
    let gib = 1u64 << 30;
    let ones = "BRANCH 1, BSWAP64 1, BYTEWISE 1, COPY_W 1, CPU32 1, DVRM 1, \
                ECDAS 1, ECREC_W 1, EQ 1, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 1, MEMW_R 1, \
                MEM_LOAD2W 1, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 1, MEM_STOREW 1, MUL 1, SHIFT 1";
    for (tables, peak, level1) in [
        (
            "CPU 5, MEM_LOAD8 1, MEMW_W 2, SHA256 3, SHA256_ROUND 145, SHA256_SCHEDULE 109",
            67.1,
            68.12,
        ),
        (
            "CPU 8, MEM_LOAD8 2, MEMW_W 3, SHA256 4, SHA256_ROUND 218, SHA256_SCHEDULE 164",
            82.3,
            101.99,
        ),
    ] {
        let cost = cost_of(&format!("{ones}, {tables}"), 66);
        let work = Workload {
            cycles: 10_000_000,
            tables: cost,
        };
        let over = tables_hold(work, 30 * gib, 30 * gib) as f64 / GIB - peak;
        assert!(
            (0.0..26.0).contains(&over),
            "{tables}: {over:.1} over the peak"
        );
        let over = cost.level1 as f64 / 1000.0 - level1;
        assert!((-0.05..5.5).contains(&over), "{tables}: level 1 {over:.1}");
    }
}

/// ★ The first table of [`FIRST_HELD`]'s kinds is not charged on top of the costs
/// that already cover it: proves the fit read hold one of each, and
/// [`the_costs_match_every_measured_prove`] holds their costs over their readings.
/// The next ones cost.
#[test]
fn a_first_table_the_fit_covers_is_not_charged_again() {
    let ones = FIRST_HELD.map(|kind| format!("{kind} 1")).join(", ");
    assert_eq!(cost_of(&ones, 0), TableCost::default());
    for kind in FIRST_HELD {
        let one = format!("{kind} 1");
        let read = |prove: &&(_, bool, _, &str, _, _, _, _, _, _)| {
            prove.1 && prove.3.split(", ").any(|table| table == one)
        };
        assert!(PROVES.iter().any(|prove| read(&prove)), "{kind}: not read");
        let price = TABLE_COSTS.iter().find(|cost| cost.0 == kind).expect(kind);
        let cost = cost_of(&format!("{kind} 5"), 0);
        assert_eq!(cost.level1, 4 * price.2, "{kind}");
    }
}

/// ★ The second check refuses by name on the exact byte: a forecast that passes the host's
/// memory with its margin left out. Between the target and there it says that the target is
/// passed, and the block goes on. It is only for a padded level 1 of a prove the plan prices:
/// without canonical tiers nothing pads it, and two cards have no plan.
#[test]
fn only_a_padded_level_1_past_the_hosts_memory_is_refused() {
    let gib = 1u64 << 30;
    let (rows, padding) = (50_000_000, 10_000_000);
    let takes = rows * LEVEL1_ROW + padding * PADDING_ROW;
    let of = |limit| Level1Plan {
        beside: 20 * gib,
        margin: 3 * gib,
        target: limit - 10 * gib,
        limit,
    };
    let least = 17 * gib + takes;
    assert!(admit_under(Some(of(least)), rows, padding).is_ok());
    let why = admit_under(Some(of(least - 1)), rows, padding).unwrap_err();
    for part in [
        "the block's memory forecast",
        "without its margin",
        "50000000 rows padded by 10000000",
        "past the host's memory",
        ": refused",
    ] {
        assert!(why.contains(part), "{why}");
    }
    let hold = 20 * gib + takes;
    for (target, passed) in [(hold, false), (hold - 1, true)] {
        let plan = of(target + 10 * gib);
        assert!(plan.admit(rows, padding).is_ok());
        let line = plan.line(rows, padding, plan.hold(rows, padding));
        assert_eq!(line.contains("GiB, passed"), passed, "{line}");
    }
    assert!(
        admit_under(Some(of(10 * gib)), rows, 0).is_ok(),
        "no padding"
    );
    assert!(admit_under(None, u64::MAX, u64::MAX).is_ok(), "no plan");
    // As a prove sets it, and as the next one clears it.
    plan_level1(Some(of(least - 1)));
    assert!(admit_level1(rows, padding).is_err());
    plan_level1(None);
    assert!(admit_level1(rows, padding).is_ok());
    // The reserve that the target leaves, and no more than the host has.
    let host = multilinear::pinned::host_memory_bytes().unwrap_or(u64::MAX);
    assert_eq!(super::memory_limit_of(110 * gib), (120 * gib).min(host));
    assert_eq!(super::memory_limit_of(gib), (11 * gib).min(host));
    assert_eq!(super::memory_limit_of(u64::MAX), host);
}

/// ★ The second check refuses no block that its header admits and the host holds: seven blocks
/// padded by 8 to 20 M rows, five on the smallest host whose header admits them and two on
/// one of 120 GiB. Its forecast is over every peak. One whose header prices level 1 far too
/// low is refused where its header admits it.
#[test]
fn a_padded_level_1_is_held_to_the_hosts_memory() {
    let gib = 1u64 << 30;
    let cost = |held, level1, finish| TableCost {
        held,
        level1,
        finish,
    };
    let plan = |work, limit: u64| {
        let pool = (limit / 4).min(30) * gib;
        let (target, limit) = ((limit - 10) * gib, limit * gib);
        assert!(
            tables_hold(work, pool, pool) <= target,
            "its header admits it"
        );
        Level1Plan::new(work, pool, pool, target, limit)
    };
    // Their headers' tables, as the plan's line gives them, level 1's rows and their
    // padding, and the process's high-water mark in GiB.
    for (name, cycles, tables, limit, rows, padding, peak) in [
        (
            "keccak4k + ecrecover + mcopy, 45 M gas",
            23_068_672,
            cost(8659, 41_060, 12_520),
            59,
            50_102_276,
            9_404_416,
            47.6,
        ),
        (
            "witness of 5,000 codes",
            16_777_216,
            cost(3730, 55_634, 4270),
            73,
            66_028_548,
            19_315_712,
            63.3,
        ),
        (
            "mainnet 26691858",
            321_912_832,
            cost(25_689, 61_431, 7063),
            88,
            73_156_612,
            11_089_920,
            65.0,
        ),
        (
            "blsmapfp, 100 M gas",
            351_272_960,
            cost(46_913, 46_371, 25_937),
            99,
            60_792_836,
            17_883_136,
            80.1,
        ),
        (
            "push32, 60 M gas",
            606_076_928,
            cost(48_677, 42_353, 8924),
            120,
            51_519_492,
            8_544_256,
            71.8,
        ),
        (
            "bls g1 msm, 60 M gas",
            338_690_048,
            cost(52_802, 46_371, 29_547),
            104,
            68_157_444,
            17_334_272,
            96.6,
        ),
        (
            "keccak of 32 bytes, chained, 60 M gas",
            369_098_752,
            cost(29_477, 100_287, 7865),
            120,
            123_469_828,
            17_596_416,
            100.6,
        ),
    ] {
        let plan = plan(Workload { cycles, tables }, limit);
        plan.admit(rows, padding)
            .unwrap_or_else(|why| panic!("{name} at {limit}: {why}"));
        let over = plan.hold(rows, padding) as f64 / GIB - peak;
        assert!(
            (1.0..17.0).contains(&over),
            "{name}: {over:.1} over the peak"
        );
    }
    // 100 M gas of KECCAK over 1 MB, never proved: planned alone.
    let work = Workload {
        cycles: 2 << 20,
        tables: cost(6598, 185_329, 6229),
    };
    let why = plan(work, 175).admit(286_390_070, 50_800_846).unwrap_err();
    assert!(why.contains("past the host's memory, 175.00 GiB"), "{why}");
}

/// The header of a finish that makes `tables` and `pages` page tables.
#[cfg(test)]
fn header_of(tables: &str, pages: usize) -> RestHeader {
    use crate::tables::page::PageConfig;
    let count = |kind: &str| {
        tables.split(", ").find_map(|table| {
            let (name, count) = table.split_once(' ').expect("a kind and its count");
            (name == kind).then(|| count.parse::<usize>().expect("a count"))
        })
    };
    let of = |kind| count(kind).unwrap_or(0);
    let page = PageConfig {
        page_base: 0,
        init_values: None,
        is_private_input: false,
    };
    RestHeader {
        table_counts: crate::TableCounts {
            cpu: of("CPU"),
            lt: of("LT"),
            memw: 0,
            memw_aligned: 0,
            load: 0,
            mul: of("MUL"),
            dvrm: of("DVRM"),
            shift: of("SHIFT"),
            branch: of("BRANCH"),
            memw_register: of("MEMW_R"),
            eq: of("EQ"),
            bytewise: of("BYTEWISE"),
            store: 0,
            cpu32: of("CPU32"),
            keccak: of("KECCAK_W"),
            keccak_rnd: of("KECCAK_RND"),
            ecsm: 0,
            ecdas: of("ECDAS"),
            hint: 0,
            copy: of("COPY_W"),
            blake3: 0,
            is_wh: 0,
            ecrec: of("ECREC_W"),
        },
        page_configs: vec![page; pages],
        public_output_bytes: Vec::new(),
        cpu_heights: Vec::new(),
        bitwise_last: true,
        bitwise_from_tables: true,
        keccak_rnd_first: true,
        pages_first: true,
        #[cfg(feature = "parallel")]
        dense_page_tables: Vec::new(),
        #[cfg(feature = "parallel")]
        decode_rows: 1 << 21,
        word_counts: super::WORD_TABLES.map(of),
        call_counts: CallTable::ALL
            .into_iter()
            .filter_map(|kind| Some([kind.id(), count(kind.name())? as u64]))
            .collect(),
        page_run_log2: 0,
    }
}

/// ★ A header is forecast on the packing its run is proved in. Blocks of SHA-256 calls whose
/// call tables leave the slot plan are packed the ordinary way: each is admitted on the
/// smallest host that holds its forecast, where a slot plan's price refused it.
#[test]
fn a_header_is_forecast_on_the_packing_its_run_is_proved_in() {
    use super::SlotPacking::{Ordinary, Plan};
    let gib = 1u64 << 30;
    let forecast = |cycles, tables, pages, packing, pool: u64| {
        let header = header_of(tables, pages);
        let work = Workload::of(cycles, &header, packing);
        tables_hold(work, pool * gib, pool * gib) as f64 / GIB
    };
    for (name, cycles, tables, pages, limit, peak) in [
        (
            "1 KiB, uncachable",
            160_432_128,
            "BRANCH 6, BSWAP64 1, BYTEWISE 7, COPY_W 3, CPU 77, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 6, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 5, MEMW_R 3, MEMW_W 13, MEM_LOAD2W 1, MEM_LOAD8 14, MEM_LOADW 3, MEM_STORE2W 2, MEM_STORE8 11, MEM_STOREW 2, MUL 1, SHA256 14, SHA256_ROUND 842, SHA256_SCHEDULE 632, SHIFT 5",
            63,
            83,
            60.0,
        ),
        (
            "1 KiB, fixed size",
            144_703_488,
            "BRANCH 6, BSWAP64 1, BYTEWISE 6, COPY_W 3, CPU 69, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 5, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 5, MEMW_R 3, MEMW_W 13, MEM_LOAD2W 1, MEM_LOAD8 14, MEM_LOADW 2, MEM_STORE2W 2, MEM_STORE8 10, MEM_STOREW 2, MUL 1, SHA256 14, SHA256_ROUND 889, SHA256_SCHEDULE 667, SHIFT 4",
            64,
            83,
            62.3,
        ),
        (
            "4 KiB, 60 M gas",
            74_448_896,
            "BRANCH 4, BSWAP64 1, BYTEWISE 3, COPY_W 1, CPU 36, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 5, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 3, MEMW_R 3, MEMW_W 14, MEM_LOAD2W 1, MEM_LOAD8 7, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 4, MEM_STOREW 1, MUL 1, SHA256 17, SHA256_ROUND 1088, SHA256_SCHEDULE 816, SHIFT 2",
            65,
            84,
            65.3,
        ),
        (
            "the longest input",
            36_700_160,
            "BRANCH 3, BSWAP64 1, BYTEWISE 2, COPY_W 1, CPU 18, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 4, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 2, MEMW_R 3, MEMW_W 15, MEM_LOAD2W 1, MEM_LOAD8 3, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 1, MEM_STOREW 1, MUL 1, SHA256 19, SHA256_ROUND 1209, SHA256_SCHEDULE 907, SHIFT 1",
            64,
            86,
            66.3,
        ),
        (
            "4 KiB, 31.5 M gas",
            39_845_888,
            "BRANCH 2, BSWAP64 1, BYTEWISE 2, COPY_W 1, CPU 19, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 3, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 2, MEMW_R 2, MEMW_W 8, MEM_LOAD2W 1, MEM_LOAD8 4, MEM_LOADW 1, MEM_STORE2W 1, MEM_STORE8 2, MEM_STOREW 1, MUL 1, SHA256 9, SHA256_ROUND 571, SHA256_SCHEDULE 429, SHIFT 1",
            65,
            55,
            35.9,
        ),
        (
            "256 bytes, uncachable",
            278_921_216,
            "BRANCH 9, BSWAP64 2, BYTEWISE 11, COPY_W 5, CPU 133, CPU32 1, DVRM 1, ECDAS 1, ECREC_W 1, EQ 8, JUMPDEST 1, KECCAK_RND 1, KECCAK_W 1, LT 9, MEMW_R 3, MEMW_W 11, MEM_LOAD2W 2, MEM_LOAD8 25, MEM_LOADW 5, MEM_STORE2W 3, MEM_STORE8 20, MEM_STOREW 3, MUL 1, SHA256 8, SHA256_ROUND 485, SHA256_SCHEDULE 364, SHIFT 9",
            61,
            80,
            56.2,
        ),
    ] {
        let now = forecast(cycles, tables, pages, Plan, limit / 4);
        assert_eq!(
            now,
            forecast(cycles, tables, pages, Ordinary, limit / 4),
            "{name}"
        );
        assert!(
            now <= (limit - 10) as f64,
            "{name}: a host of {limit} GiB admits it"
        );
        let over = now - peak;
        assert!(
            (2.0..14.0).contains(&over),
            "{name}: {over:.1} over the peak"
        );
        let slots = tables_hold(
            Workload {
                cycles,
                tables: cost_of(tables, pages as u64),
            },
            20 * gib,
            20 * gib,
        );
        assert!(slots > 220 * gib, "{name}: in slot groups");
    }
}

/// ★ The packer and the forecast take the same packing, on both sides of the threshold: a run of
/// 127 or 128 groups by the replay stays in the slot plan, one of 129 leaves it. The packer reads
/// its tables' AIRs, the forecast the header.
#[test]
fn the_packer_and_the_forecast_leave_the_slot_plan_together() {
    use super::SlotPacking::{Ordinary, Plan};
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let program = Elf::load(&elf).expect("the ELF loads");
    for (rounds, schedules, leaves) in [(70, 57, false), (70, 58, false), (70, 59, true)] {
        let tables = format!(
            "CPU 7, KECCAK_RND 20, LT 2, MUL 9, DVRM 9, ECDAS 2, SHA256 1, SHA256_ROUND {rounds}, SHA256_SCHEDULE {schedules}, SHA256_K 1"
        );
        let header = header_of(&tables, 60);
        let airs = crate::test_utils::word_airs(
            &program,
            &stark::proof::options::ProofOptions::default_test_options(),
            &header.table_counts,
            vec![4; header.table_counts.cpu],
            &[],
            header.word_counts,
            &[],
            &header.call_counts,
        );
        let names = airs.air_refs();
        let names = names.iter().map(|air| air.name());
        assert_eq!(
            super::slot_plan::names_leave_slots(names),
            leaves,
            "{tables}"
        );
        let level1 = |packing| Workload::of(1 << 26, &header, packing).tables.level1;
        let slots = cost_of(&tables.replace(", SHA256_K 1", ""), 60).level1;
        assert!(level1(Ordinary) < slots);
        assert_eq!(
            level1(Plan),
            if leaves { level1(Ordinary) } else { slots },
            "{tables}"
        );
    }
}

/// ★ The replay of the group count rests on one property: a run's call tables reach the
/// packer kind by kind, in the order the header states them. They come in AIR order, and
/// here is that order, as the finish hands it on with KECCAK_RND first and BITWISE last.
#[test]
fn call_tables_reach_the_packer_kind_by_kind() {
    use crate::tables::trace_builder::hand_on_order_first;
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let program = Elf::load(&elf).expect("the ELF loads");
    let tables = "CPU 2, KECCAK_RND 3, KECCAK_W 1, LT 2, MUL 1, ECDAS 2, ECREC_W 1, SHA256 2, SHA256_ROUND 5, SHA256_SCHEDULE 4, SHA256_K 1, ARITH256 2, BLAKE2B 1, BLAKE2B_ROUND 3";
    let header = header_of(tables, 0);
    let airs = crate::test_utils::word_airs(
        &program,
        &stark::proof::options::ProofOptions::default_test_options(),
        &header.table_counts,
        vec![4; header.table_counts.cpu],
        &[],
        header.word_counts,
        &[],
        &header.call_counts,
    );
    let kinds: Vec<String> = airs
        .air_refs()
        .iter()
        .map(|air| super::slot_plan::kind_of(air.name()))
        .collect();
    let keccak: Vec<usize> = (0..kinds.len())
        .filter(|&at| kinds[at] == "KECCAK_RND")
        .collect();
    let calls: Vec<(String, u64)> = header
        .call_counts
        .iter()
        .map(|&[id, tables]| (CallTable::from_id(id).expect("known").name().into(), tables))
        .collect();
    let mut came: Vec<(String, u64)> = Vec::new();
    for at in hand_on_order_first(kinds.len(), &keccak, Some(0)) {
        let kind = &kinds[at];
        if !calls.iter().any(|(name, _)| name == kind) {
            continue;
        }
        match came.last_mut() {
            Some((last, tables)) if last == kind => *tables += 1,
            _ => came.push((kind.clone(), 1)),
        }
    }
    assert_eq!(came, calls);
}

/// ★ What BLAKE2b takes beyond its tables is charged once a block: a block of many
/// short calls, which fill several tables, pays for the further ones their own cost.
#[test]
fn blake2b_is_charged_once_beyond_its_tables() {
    let finish = |tables| cost_of(&format!("BLAKE2B {tables}"), 0).finish;
    let table = TABLE_COSTS.iter().find(|cost| cost.0 == "BLAKE2B");
    let table = table.expect("priced").3;
    assert_eq!(finish(0), 0);
    assert_eq!(finish(1), table + BLAKE2B_ONCE);
    assert_eq!(finish(5) - finish(1), 4 * table);
}

/// ★ Between two headers, more tables never forecast less, no table takes a forecast
/// under the cycles' fit, and a block whose tables are known keeps the margin above what it has
/// already taken, or 1 GiB of it for an almost empty program.
#[test]
fn more_tables_never_forecast_less() {
    let gib = 1u64 << 30;
    let plan = |work, observed| MemoryPlan::new(work, 16 * gib, 16 * gib, observed, 0, 0).hold;
    for cycles in [1 << 20, 100_000_000, 600_000_000] {
        for kind in TABLE_COSTS.iter().map(|cost| cost.0) {
            let mut last = (16 * gib).saturating_add(cycles * 74);
            for tables in [2, 40, 400] {
                let mut work = Workload::cycles(cycles);
                work.tables.add(kind, tables, false);
                assert!(plan(work, 0) >= last, "{kind} {tables}");
                let kept = if cycles == 1 << 20 { 501 } else { 503 };
                assert!(plan(work, 500 * gib) >= kept * gib, "{kind} {tables}");
                last = plan(work, 0);
            }
        }
        let walk = Workload::cycles(cycles);
        assert_eq!(plan(walk, 500 * gib), 500 * gib, "no table counted yet");
    }
}

/// ★ The walk refuses no prove here that its header would admit, on hosts of 20 to
/// 160 GiB: its forecast can be the higher one, but not where it decides.
#[test]
fn the_walk_admits_what_the_header_admits() {
    let gib = 1u64 << 30;
    for (name, _, cycles, tables, pages, ..) in PROVES {
        for limit in 20..=160u64 {
            let pool = if limit >= 112 { 30 } else { limit / 4 } * gib;
            let target = (limit - 10) * gib;
            let admits = |tables| {
                let cycles = cycles * 100_000;
                MemoryPlan::new(Workload { cycles, tables }, pool, pool, 0, 0, target)
                    .held()
                    .check_target(target)
                    .is_ok()
            };
            assert!(
                admits(TableCost::default()) || !admits(cost_of(tables, pages)),
                "{name} at {limit}"
            );
        }
    }
}

/// ★ Every kind a block's groups take, and every call table, has a cost of its
/// own but those the constants hold: a new kind without one fails here instead of
/// going uncounted.
#[test]
fn every_table_kind_has_a_cost() {
    use super::slot_plan::{FINISH_LIST, WALK_KINDS, WALK_LIST};
    let calls = (0..=64).filter_map(CallTable::from_id).map(CallTable::name);
    let kinds = FINISH_LIST
        .iter()
        .chain(&WALK_LIST)
        .map(|kind| kind.0)
        .chain(WALK_KINDS)
        .chain(super::WORD_TABLES)
        .chain(calls)
        .filter(|kind| {
            ![CallTable::Sha256K, CallTable::JumpdestStep]
                .iter()
                .any(|constant| constant.name() == *kind)
        });
    for kind in kinds {
        assert!(
            TABLE_COSTS.iter().any(|cost| cost.0 == kind),
            "{kind} has no cost"
        );
    }
    let mut unknown = TableCost::default();
    unknown.add("a kind of no list", 1, false);
    assert_eq!((unknown.held, unknown.level1, unknown.finish), UNPRICED);
}

#[test]
fn memory_plan_keeps_measured_work_when_it_fits() {
    let gib = 1u64 << 30;
    for (cycles, pool, target) in [
        (121_000_000, 16, 54),
        (245_000_000, 16, 54),
        (121_000_000, 12, 38),
    ] {
        let plan = MemoryPlan::new(
            Workload::cycles(cycles),
            pool * gib,
            pool * gib,
            0,
            24 * gib,
            target * gib,
        );
        assert!(plan.hold <= target * gib, "{plan:?}");
        assert_eq!(plan.drop_bytes, 0);
    }
}

#[test]
fn memory_plan_counts_the_large_blocks_pageable_spill() {
    let gib = 1u64 << 30;
    let ample = MemoryPlan::new(
        Workload::cycles(245_000_000),
        16 * gib,
        16 * gib,
        0,
        25 * gib,
        54 * gib,
    );
    assert!(ample.hold >= 48 * gib && ample.hold <= 54 * gib);
    assert_eq!(ample.drop_bytes, 0);
    let tight = MemoryPlan::new(
        Workload::cycles(245_000_000),
        12 * gib,
        12 * gib,
        0,
        25 * gib,
        38 * gib,
    );
    assert!(tight.floor() >= 44 * gib);
    assert_eq!(tight.drop_bytes, 0);
}

#[test]
fn memory_plan_does_not_charge_short_blocks_for_a_full_finish() {
    let gib = 1u64 << 30;
    let plan = MemoryPlan::new(Workload::cycles(1 << 20), 0, 0, 0, 18 * gib, 4 * gib);
    assert!(plan.hold < 3 * gib);
    assert_eq!(plan.drop_bytes, 0);
}

#[test]
fn memory_plan_covers_the_largest_measured_pageable_peak() {
    let gib = 1u64 << 30;
    let plan = MemoryPlan::new(
        Workload::cycles(318_301_512),
        30 * gib,
        30 * gib,
        0,
        26 * gib,
        102 * gib,
    );
    assert!(plan.hold >= 62 * gib && plan.hold <= 63 * gib, "{plan:?}");
    assert_eq!(plan.drop_bytes, 0);
}

/// ★ Where no table may be dropped, a block only regeneration would fit is refused by name with its
/// forecast and target, and a block that fits is planned with the same figures.
#[test]
fn memory_plan_refuses_by_its_hold_when_nothing_drops() {
    let gib = 1u64 << 30;
    let plan = |cycles, target| {
        MemoryPlan::new(
            Workload::cycles(cycles),
            30 * gib,
            30 * gib,
            0,
            26 * gib,
            target * gib,
        )
    };
    let large = plan(1_060_000_000, 178);
    assert!(large.hold > 178 * gib && large.drop_bytes > 0, "{large:?}");
    assert!(large.check_target(178 * gib).is_ok());
    let held = large.held();
    assert_eq!(held.drop_bytes, 0);
    let why = format!("{:?}", held.check_target(178 * gib).unwrap_err());
    for part in [
        format!("{:.2} GiB, is past", held.hold as f64 / GIB),
        "target, 178.00 GiB".into(),
        "host memory".into(),
        REGEN_OFF_UNDER_SLOTS.into(),
    ] {
        assert!(why.contains(&part), "{part}: {why}");
    }
    let small = plan(51_380_224, 115);
    let held = small.held();
    assert!(held.check_target(115 * gib).is_ok());
    assert_eq!(
        (held.hold, held.full_regen, held.floor(), held.drop_bytes),
        (
            small.hold,
            small.full_regen,
            small.floor(),
            small.drop_bytes
        )
    );
}

/// The warning names the forecast and the target.
#[test]
fn an_uncovered_run_past_its_target_is_warned_of_with_both_figures() {
    let gib = 1u64 << 30;
    let line = uncovered_line(120 * gib, 115 * gib);
    for part in [
        "MEMORY WARNING",
        "120.00 GiB",
        "115.00 GiB",
        "every table is held",
    ] {
        assert!(line.contains(part), "{part}: {line}");
    }
}

/// `always` is refused under the slot plan and nowhere else; `auto` holds every table there.
#[test]
fn live_regeneration_is_off_under_the_slot_plan() {
    for (mode, off) in [
        (RegenMode::Off, false),
        (RegenMode::Shadow, false),
        (RegenMode::Auto, true),
    ] {
        assert_eq!(regen_off(mode, true).unwrap(), off, "{mode:?}");
        assert!(!regen_off(mode, false).unwrap(), "{mode:?}");
    }
    assert!(!regen_off(RegenMode::Always, false).unwrap());
    let why = format!("{:?}", regen_off(RegenMode::Always, true).unwrap_err());
    assert!(why.contains(REGEN_OFF_UNDER_SLOTS), "{why}");
}

#[test]
fn memory_plan_budgets_only_feasible_savings() {
    let gib = 1u64 << 30;
    let target = 135 * gib;
    let plan = MemoryPlan::new(
        Workload::cycles(800_000_000),
        16 * gib,
        16 * gib,
        40 * gib,
        26 * gib,
        target,
    );
    assert!(plan.hold > target);
    assert!(plan.full_regen <= target);
    assert_eq!(plan.drop_bytes, plan.hold + plan.regen_workspace - target);
    let impossible = MemoryPlan::new(
        Workload::cycles(800_000_000),
        16 * gib,
        16 * gib,
        137 * gib,
        26 * gib,
        target,
    );
    assert!(impossible.floor() >= 137 * gib);
    assert_eq!(impossible.drop_bytes, 0);
}

/// Replay state, outstanding log windows and generator outputs, plus the
/// two deposit windows. Generator space covers the frontier of each window,
/// which may admit a single table larger than its configured byte limit.
pub(super) fn memory_workspace_bytes(cycles: u64, windows: [u64; 2]) -> u64 {
    let workers = (regen_generators() + rest_generators()) as u64;
    let generator = cycles
        .saturating_mul(74)
        .min(18 << 30)
        .saturating_mul(workers)
        .div_ceil((REGEN_GENERATORS + REGEN_REST_GENERATORS) as u64);
    regen_reserve_bytes()
        .max(generator)
        .saturating_add(windows[0])
        .saturating_add(windows[1])
}

fn gib_knob(var: &str, default: f64) -> u64 {
    let gib = math::env_word::number::<f64>(var).unwrap_or(default);
    (gib * GIB) as u64
}

/// The streamed chunks' regenerator's generator threads when nothing is set.
/// It runs beside phase A's finish, where more threads slow the finish.
pub(crate) const REGEN_GENERATORS: usize = 3;

/// The rest's regenerator's generator threads when nothing is set. It runs
/// only beside phase B.
///
/// On a 118 GiB host the large block drops 92.36 GiB in phase A. With both
/// regenerators on 3 threads, phase B waited 1.4-2.2 s for the rest's tables;
/// with both on 6 it never waited, and the whole block took 1.44 s less with
/// the argue's round slot on. With the streamed one on 3 and the rest's on 4
/// it never waited either, and took a further 0.62 s less than both on 6:
/// phase A 0.33 s and the argue 0.28 s, with fewer threads beside them; 5 and
/// 6 for the rest gained less (RTX 5090, Ryzen 9950X). The median block drops
/// nothing.
pub(crate) const REGEN_REST_GENERATORS: usize = 4;

/// Generator threads of the streamed chunks' regenerator:
/// `LAMBDA_VM_BLOCK_REGEN_GENERATORS` (1..=16), unset [`REGEN_GENERATORS`].
pub(crate) fn regen_generators() -> usize {
    parse_generators(math::env_word::read("LAMBDA_VM_BLOCK_REGEN_GENERATORS").as_deref())
}

fn parse_generators(value: Option<&str>) -> usize {
    parse_count(value).unwrap_or(REGEN_GENERATORS)
}

/// Generator threads of the rest's regenerator:
/// `LAMBDA_VM_BLOCK_REGEN_REST_GENERATORS` (1..=16); unset, the count
/// `LAMBDA_VM_BLOCK_REGEN_GENERATORS` sets, so that knob alone still sets both;
/// neither set, [`REGEN_REST_GENERATORS`].
pub(crate) fn rest_generators() -> usize {
    parse_rest_generators(
        math::env_word::read("LAMBDA_VM_BLOCK_REGEN_REST_GENERATORS").as_deref(),
        math::env_word::read("LAMBDA_VM_BLOCK_REGEN_GENERATORS").as_deref(),
    )
}

fn parse_rest_generators(rest: Option<&str>, shared: Option<&str>) -> usize {
    parse_count(rest)
        .or_else(|| parse_count(shared))
        .unwrap_or(REGEN_REST_GENERATORS)
}

/// A generator count from 1 to 16; out of that range, `None` (the default).
/// A word that is not a number refuses the run ([`math::env_word::number_word`]).
fn parse_count(value: Option<&str>) -> Option<usize> {
    math::env_word::number_word::<usize>("LAMBDA_VM_BLOCK_REGEN_GENERATORS", value)
        .unwrap_or_else(|why| panic!("{why}"))
        .filter(|n| (1..=16).contains(n))
}

/// Packed columns' shape and digest ([`stark::regen::digest_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Packed {
    pub(crate) digest: [u64; 2],
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) bytes: usize,
}

impl Packed {
    pub(crate) fn of(packed: &multilinear::narrow::NarrowColumns) -> Self {
        Self {
            digest: stark::regen::digest_of(packed),
            rows: packed.rows(),
            cols: packed.cols(),
            bytes: packed.data().len(),
        }
    }
}

/// A regenerated chunk that is not the one phase A committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RegenMismatch {
    pub(crate) table: StreamTable,
    pub(crate) index: usize,
    pub(crate) want: Packed,
    pub(crate) got: Packed,
}

impl std::fmt::Display for RegenMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (w, g) = (&self.want, &self.got);
        write!(
            f,
            "{:?}[{}]: regenerated {} rows × {} columns, {} B, digest {:016x}{:016x}; phase A \
             committed {} × {}, {} B, digest {:016x}{:016x}",
            self.table,
            self.index,
            g.rows,
            g.cols,
            g.bytes,
            g.digest[0],
            g.digest[1],
            w.rows,
            w.cols,
            w.bytes,
            w.digest[0],
            w.digest[1],
        )
    }
}

/// The check every regenerated chunk passes before anything reads it: its
/// packed shape and digest are the ones phase A recorded.
pub(crate) fn check_regenerated(
    table: StreamTable,
    index: usize,
    want: &Packed,
    got: &Packed,
) -> Result<(), RegenMismatch> {
    if want == got {
        Ok(())
    } else {
        Err(RegenMismatch {
            table,
            index,
            want: *want,
            got: *got,
        })
    }
}

/// A streamed chunk as phase A made it (D-REGEN §2.1): which chunk it is,
/// where its ops lie in the run, and its packed columns' digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Recipe {
    pub(crate) table: StreamTable,
    pub(crate) index: usize,
    /// Its ops (all streamed chunks are full).
    pub(crate) ops: usize,
    /// The window its first op lies in and its offset in that window's
    /// list, when phase A's windows were counted.
    pub(crate) first: Option<(usize, usize)>,
    /// The window whose hand-out completed it.
    pub(crate) last_window: usize,
    /// Its place in phase A's hand-out: its rank, and its place in the
    /// packer's order.
    pub(crate) order: usize,
    /// Its packed columns, once the thread that generated them digested them.
    pub(crate) packed: Option<Packed>,
}

impl Recipe {
    /// Its main cells, once packed.
    pub(crate) fn cells(&self) -> Option<u64> {
        self.packed.map(|p| (p.rows * p.cols) as u64)
    }
}

/// A streamed table's place in the recorder's lists: [`StreamTable::ALL`]'s,
/// KECCAK_RND aside (its streamed chunks keep their place in the hand-out but
/// are never recorded: [`Recorder::window`]).
fn slot(table: StreamTable) -> Option<usize> {
    match table {
        StreamTable::Cpu => Some(0),
        StreamTable::MemwRegister => Some(1),
        StreamTable::Lt => Some(2),
        StreamTable::Shift => Some(3),
        StreamTable::KeccakRnd => None,
        // A word family's chunks are never recorded: kept, not regenerated.
        StreamTable::MemLoad8
        | StreamTable::MemStore8
        | StreamTable::MemLoadW
        | StreamTable::MemStoreW
        | StreamTable::MemLoad2W
        | StreamTable::MemStore2W
        | StreamTable::MemwW => None,
    }
}

/// Phase A's recipes: fed by the accumulator (each window's list lengths,
/// then the chunks it handed out) and by the threads that generate the
/// streamed chunks (their digests).
#[derive(Default)]
pub(crate) struct Recorder {
    inner: Mutex<Recorded>,
    /// Whether the layout's threads digest each chunk as they generate it
    /// (the shadow; live regeneration digests what it drops, at the drop).
    digests: bool,
    /// Whether a chunk held as records stays on the host, with no rank
    /// (a test's `Deviations::records_keep`), instead of parking and dropping
    /// as its records like any chunk.
    keep_records: bool,
}

#[derive(Default)]
struct Recorded {
    /// Per streamed table, its list's length at the end of each window.
    ends: [Vec<usize>; 4],
    windows: usize,
    recipes: BTreeMap<(usize, usize), Recipe>,
    /// Each recipe's chunk, by its place in the hand-out; `None` for a chunk
    /// held as the records its rows come from (`ChunkJob::is_records`) when
    /// those are kept ([`Recorder::keep_records`]): such a chunk is never
    /// dropped and has no recipe.
    by_order: Vec<Option<(StreamTable, usize)>>,
    /// Digests for a chunk with no recipe, and chunks of a table no recipe
    /// can hold.
    stray: usize,
    /// The rest's tables phase B can build again (N3), by their place among
    /// the rest's laid-out tables, and the block index of the rest's first.
    rest: std::collections::HashMap<usize, (RegenFamily, usize)>,
    rest_base: Option<usize>,
    /// When phase A commits the streamed chunks in another order than the
    /// hand-out's (KECCAK_RND's own groups,
    /// [`Recorder::commits_out_of_order`]): the hand-out place of each table
    /// in phase A's order of tables (`None`: not a streamed chunk, or a
    /// LOCAL_BYTES table), as its group closes. `None`: the same order, so a
    /// table's block index is its hand-out place.
    block_ranks: Option<Vec<Option<usize>>>,
}

impl Recorder {
    /// A recorder whose layout threads digest each chunk (`digests`, the
    /// shadow's) or not (live regeneration's).
    pub(crate) fn new(digests: bool) -> Self {
        Self {
            digests,
            ..Self::default()
        }
    }

    /// Chunks held as records keep their place in the hand-out but get no
    /// recipe and no rank: they are never dropped, and no regenerator waits on
    /// their fate.
    pub(crate) fn keep_records(mut self) -> Self {
        self.keep_records = true;
        self
    }

    /// The `k`-th table of the rest laid out is `family`'s `j`-th
    /// (`KECCAK_RND[j]`, `LT[j]`): phase B can build it again.
    pub(crate) fn rest_tag(&self, k: usize, family: RegenFamily, j: usize) {
        self.lock().rest.insert(k, (family, j));
    }

    /// The block index of the rest's first table, once the streamed chunks
    /// are all placed.
    pub(crate) fn rest_base(&self) -> Option<usize> {
        self.lock().rest_base
    }

    /// The rest's tables start at block index `base` (every streamed chunk
    /// placed before them).
    pub(crate) fn set_rest_base(&self, base: usize) {
        self.lock().rest_base = Some(base);
    }

    /// The rest table phase B can build again at block index `t`.
    pub(crate) fn rest_at(&self, t: usize) -> Option<(RegenFamily, usize)> {
        let recorded = self.lock();
        let k = t.checked_sub(recorded.rest_base?)?;
        recorded.rest.get(&k).copied()
    }

    /// Each rest table phase B can build again, by family and index: its
    /// block index.
    pub(crate) fn rest_blocks(&self) -> std::collections::HashMap<(RegenFamily, usize), usize> {
        let recorded = self.lock();
        let Some(base) = recorded.rest_base else {
            return std::collections::HashMap::new();
        };
        recorded
            .rest
            .iter()
            .map(|(&k, &key)| (key, base + k))
            .collect()
    }

    /// Whether the layout's threads digest each chunk ([`Self::packed`]).
    pub(crate) fn digests(&self) -> bool {
        self.digests
    }

    /// Phase A commits the streamed chunks in another order than the
    /// hand-out's: each group's places are noted as it closes
    /// ([`Self::committed`]) and [`Self::handout_place_of`] reads them.
    pub(crate) fn commits_out_of_order(&self) {
        self.lock().block_ranks.get_or_insert_with(Vec::new);
    }

    /// A closed group's tables, in order: each one's hand-out place, `None`
    /// for a table that is not a streamed chunk. Groups in the order they
    /// close (phase A's).
    pub(crate) fn committed(&self, places: &[Option<usize>]) {
        if let Some(ranks) = self.lock().block_ranks.as_mut() {
            ranks.extend_from_slice(places);
        }
    }

    /// The hand-out place of the table phase A holds at `place` in its order
    /// of tables, whose block index is `t`: `t` itself when phase A commits
    /// the streamed chunks in hand-out order, else what its group noted at
    /// `place` (the groups' places are noted in phase A's order; `None`: not a
    /// streamed chunk, or not closed yet).
    pub(crate) fn handout_place_of(&self, place: usize, t: usize) -> Option<usize> {
        match &self.lock().block_ranks {
            None => Some(t),
            Some(ranks) => ranks.get(place).copied().flatten(),
        }
    }

    /// The chunk handed out `order`-th, when one was and phase B can rebuild
    /// it: phase A places the streamed chunks first, in hand-out order, so it
    /// is the table at block index `order`. A chunk held as its records when
    /// those are kept ([`Self::keep_records`]) is never dropped: `None`, so it
    /// has no rank and no regenerator waits on its fate.
    pub(crate) fn chunk_at(&self, order: usize) -> Option<(StreamTable, usize)> {
        self.lock().by_order.get(order).copied().flatten()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Recorded> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The next window, with the ops it added to each streamed table's list
    /// ([`StreamTable::ALL`] order, KECCAK_RND aside), and the chunks its
    /// hand-out completed, in hand-out order.
    pub(crate) fn window(&self, added: [usize; 4], jobs: &[ChunkJob]) {
        let mut r = self.lock();
        let w = r.windows;
        r.windows += 1;
        for (t, n) in added.into_iter().enumerate() {
            let end = r.ends[t].last().copied().unwrap_or(0) + n;
            r.ends[t].push(end);
        }
        for job in jobs {
            // Held as its records and kept, or a KECCAK_RND chunk (no
            // regenerator cuts one; never dropped): in its place in the
            // hand-out, with no recipe.
            if (job.is_records() && self.keep_records) || job.table == StreamTable::KeccakRnd {
                r.by_order.push(None);
                continue;
            }
            // A word family's chunk (no regenerator cuts one; kept, never
            // dropped) holds its place in the hand-out too, or every chunk
            // after it would take the rank of the one before.
            let Some(t) = slot(job.table) else {
                r.by_order.push(None);
                continue;
            };
            let ops = job.op_count();
            let start = job.index * ops;
            let first = first_window(&r.ends[t], start);
            // Its place in the hand-out, the chunks held as records counted.
            let order = r.by_order.len();
            r.by_order.push(Some((job.table, job.index)));
            r.recipes.insert(
                (t, job.index),
                Recipe {
                    table: job.table,
                    index: job.index,
                    ops,
                    first,
                    last_window: w,
                    order,
                    packed: None,
                },
            );
        }
    }

    /// The packed columns of chunk `index` of `table`, as the thread that
    /// generated them holds them.
    pub(crate) fn packed(
        &self,
        table: StreamTable,
        index: usize,
        packed: &multilinear::narrow::NarrowColumns,
    ) {
        let packed = Packed::of(packed);
        let mut r = self.lock();
        match slot(table).and_then(|t| r.recipes.get_mut(&(t, index))) {
            Some(recipe) => recipe.packed = Some(packed),
            None => r.stray += 1,
        }
    }

    /// The recipes in hand-out order, and the digests that found no recipe.
    pub(crate) fn recipes(&self) -> (Vec<Recipe>, usize) {
        let r = self.lock();
        let mut recipes: Vec<Recipe> = r.recipes.values().cloned().collect();
        recipes.sort_by_key(|recipe| recipe.order);
        (recipes, r.stray)
    }
}

/// The window op `start` of a list lies in, and its offset in that window's
/// part, from the list's length at the end of each window (`ends`).
fn first_window(ends: &[usize], start: usize) -> Option<(usize, usize)> {
    let w = ends.iter().position(|&end| end > start)?;
    let before = if w == 0 { 0 } else { ends[w - 1] };
    Some((w, start - before))
}

/// Phase A's recorder under `mode`, when phase A can feed it: `streams` (it
/// streams its windows and generates each streamed chunk packed, G-pack).
/// None otherwise, saying why.
pub(crate) fn recorder(mode: RegenMode, streams: bool) -> Option<Recorder> {
    match (mode, streams) {
        (RegenMode::Off, _) => None,
        (_, true) => Some(Recorder::new(mode == RegenMode::Shadow)),
        (_, false) => {
            eprintln!(
                "BLOCK REGEN: {mode:?} wanted, but phase A does not stream its chunks packed (windows, \
                 G-pack, narrow groups): off"
            );
            None
        }
    }
}

/// This thread's CPU time so far, in seconds (Linux,
/// `/proc/thread-self/schedstat`).
fn thread_cpu_secs() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let ns: f64 = s.split_whitespace().next()?.parse().ok()?;
    Some(ns / 1e9)
}

/// The CPU a thread used between two readings.
fn cpu_since(start: Option<f64>) -> Option<f64> {
    Some(thread_cpu_secs()? - start?)
}

/// A chunk the shadow regenerated and checked.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Regenerated {
    pub(crate) table: StreamTable,
    pub(crate) index: usize,
    /// Seconds from the regenerator's start to the chunk checked.
    pub(crate) ready: f64,
    pub(crate) matched: bool,
    pub(crate) bytes: usize,
}

/// What the shadow regenerator did.
#[derive(Debug)]
pub(crate) struct ShadowReport {
    /// Recipes it was given, and of those with no digest (not regenerated).
    pub(crate) recipes: usize,
    pub(crate) undigested: usize,
    pub(crate) regenerated: Vec<Regenerated>,
    pub(crate) mismatches: Vec<RegenMismatch>,
    /// Chunks whose generation failed (a panic caught, columns that would not
    /// pack).
    pub(crate) failures: Vec<String>,
    /// Chunks cut that phase A did not stream (the finish's), not generated.
    pub(crate) beyond: usize,
    pub(crate) windows: usize,
    pub(crate) cycles: usize,
    /// Seconds from its start to its last chunk checked, or to its stop.
    pub(crate) wall: f64,
    /// Thread CPU seconds: the executor, the walker (with the slicer and its
    /// start state), the generators summed (Linux only).
    pub(crate) cpu: [Option<f64>; 3],
    pub(crate) generators: usize,
    /// Why it stopped before the end, if it did.
    pub(crate) error: Option<String>,
    /// The walker's carried memory state, in bytes, at its end.
    pub(crate) state_bytes: usize,
}

impl ShadowReport {
    fn new(recipes: usize, undigested: usize, generators: usize) -> Self {
        Self {
            recipes,
            undigested,
            regenerated: Vec::new(),
            mismatches: Vec::new(),
            failures: Vec::new(),
            beyond: 0,
            windows: 0,
            cycles: 0,
            wall: 0.0,
            cpu: [None; 3],
            generators,
            error: None,
            state_bytes: 0,
        }
    }

    /// The regenerator's CPU seconds, its three parts summed (Linux only).
    pub(crate) fn cpu_total(&self) -> Option<f64> {
        Some(self.cpu[0]? + self.cpu[1]? + self.cpu[2]?)
    }

    /// Recipes with a digest the shadow neither checked nor failed.
    pub(crate) fn missing(&self) -> usize {
        (self.recipes - self.undigested)
            .saturating_sub(self.regenerated.len() + self.failures.len())
    }

    /// The `BLOCK REGEN shadow` line.
    pub(crate) fn line(&self) -> String {
        let n = self.regenerated.len();
        let bytes: usize = self.regenerated.iter().map(|r| r.bytes).sum();
        let secs = |s: Option<f64>| s.map_or("n/a".to_string(), |s| format!("{s:.1}"));
        let (first, last) = self
            .regenerated
            .iter()
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), r| {
                (lo.min(r.ready), hi.max(r.ready))
            });
        format!(
            "BLOCK REGEN shadow: {n} of {} chunks regenerated · {} mismatches · {} failed · {} \
             missing · {} undigested · {} not streamed (skipped) · {} windows walked ({:.2} M \
             cycles) · {:.2} GiB packed · ready from {:.2} s to {:.2} s · wall {:.2} s · CPU exec {} \
             · walk {} · {} generators {} = {} s · walk state {:.2} GiB{}",
            self.recipes,
            self.mismatches.len(),
            self.failures.len(),
            self.missing(),
            self.undigested,
            self.beyond,
            self.windows,
            self.cycles as f64 / 1e6,
            bytes as f64 / GIB,
            if first.is_finite() { first } else { 0.0 },
            last,
            self.wall,
            secs(self.cpu[0]),
            secs(self.cpu[1]),
            self.generators,
            secs(self.cpu[2]),
            secs(self.cpu_total()),
            self.state_bytes as f64 / GIB,
            self.error
                .as_ref()
                .map_or(String::new(), |e| format!(" · stopped: {e}")),
        )
    }
}

/// The shadow regenerator (D-REGEN §2.3, sequential form): `builder` walks
/// the run of `program` on `private_input`, executed `window` cycles at a
/// time on a thread of its own, and every chunk it cuts that has a digested
/// recipe is generated in `form`, packed if it is not, and checked on one of
/// `generators` threads, then dropped. Every time is from `started`. Stops
/// when every recipe is checked, on an error (reported), or when `stop` is
/// set. Never panics: a panic in generation counts as that chunk's failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_shadow(
    program: &Elf,
    private_input: &[u8],
    mut builder: RegenBuilder,
    window: usize,
    recipes: &[Recipe],
    generators: usize,
    form: TraceForm,
    started: Instant,
    stop: &AtomicBool,
) -> ShadowReport {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc;
    let wanted: BTreeMap<(usize, usize), Packed> = recipes
        .iter()
        .filter_map(|r| Some(((slot(r.table)?, r.index), r.packed?)))
        .collect();
    let mut report = ShadowReport::new(recipes.len(), recipes.len() - wanted.len(), generators);
    if wanted.is_empty() {
        return report;
    }
    let generators = generators.max(1);
    let left = AtomicUsize::new(wanted.len());
    let done = AtomicBool::new(false);
    let regenerated = Mutex::new(Vec::with_capacity(wanted.len()));
    let mismatches = Mutex::new(Vec::new());
    let failures = Mutex::new(Vec::new());
    let last_ready = Mutex::new(0.0f64);
    let quit = || stop.load(Ordering::Relaxed) || done.load(Ordering::Relaxed);
    let (job_tx, job_rx) = mpsc::sync_channel::<(ChunkJob, Packed)>(2 * generators);
    let job_rx = Mutex::new(job_rx);
    std::thread::scope(|s| {
        let (log_tx, log_rx) = mpsc::sync_channel::<Vec<executor::vm::logs::Log>>(2);
        let quit = &quit;
        let exec = std::thread::Builder::new()
            .name("regen-exec".to_string())
            .spawn_scoped(s, move || {
                let cpu0 = thread_cpu_secs();
                let run = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
                    let mut executor = Executor::new(program, private_input.to_vec())
                        .map_err(|e| format!("the executor: {e}"))?;
                    while let Some(logs) = executor
                        .resume_with_limit(window)
                        .map_err(|e| format!("the execution: {e}"))?
                    {
                        if quit() || log_tx.send(logs.to_vec()).is_err() {
                            break;
                        }
                    }
                    Ok(())
                }))
                .unwrap_or_else(|_| Err("the executor panicked".to_string()));
                (run, cpu_since(cpu0))
            });
        let exec = match exec {
            Ok(exec) => exec,
            Err(e) => {
                report.error = Some(format!("the executor thread did not start: {e}"));
                return;
            }
        };
        let mut gens = Vec::with_capacity(generators);
        for g in 0..generators {
            let (job_rx, regenerated, mismatches, failures, left, last_ready, done) = (
                &job_rx,
                &regenerated,
                &mismatches,
                &failures,
                &left,
                &last_ready,
                &done,
            );
            let spawned =
                std::thread::Builder::new()
                    .name(format!("regen-gen-{g}"))
                    .spawn_scoped(s, move || {
                        let cpu0 = thread_cpu_secs();
                        loop {
                            let next = job_rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                            let Ok((job, want)) = next else {
                                break;
                            };
                            if stop.load(Ordering::Relaxed) {
                                continue;
                            }
                            let (table, index) = (job.table, job.index);
                            let got = catch_unwind(AssertUnwindSafe(|| {
                                let mut trace = job.generate_as(form).trace;
                                trace
                                    .pack_main_narrow()
                                    .then(|| trace.narrow_main().map(Packed::of))
                            }));
                            let ready = started.elapsed().as_secs_f64();
                            let got = match got {
                                Ok(Some(Some(got))) => got,
                                Ok(_) => {
                                    failures.lock().unwrap_or_else(|e| e.into_inner()).push(
                                        format!("{table:?}[{index}]: the columns did not pack"),
                                    );
                                    continue;
                                }
                                Err(_) => {
                                    failures
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .push(format!("{table:?}[{index}]: generation panicked"));
                                    continue;
                                }
                            };
                            let matched = match check_regenerated(table, index, &want, &got) {
                                Ok(()) => true,
                                Err(mismatch) => {
                                    mismatches
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .push(mismatch);
                                    false
                                }
                            };
                            regenerated.lock().unwrap_or_else(|e| e.into_inner()).push(
                                Regenerated {
                                    table,
                                    index,
                                    ready,
                                    matched,
                                    bytes: got.bytes,
                                },
                            );
                            {
                                let mut last = last_ready.lock().unwrap_or_else(|e| e.into_inner());
                                *last = last.max(ready);
                            }
                            if left.fetch_sub(1, Ordering::Relaxed) == 1 {
                                done.store(true, Ordering::Relaxed);
                            }
                        }
                        cpu_since(cpu0)
                    });
            match spawned {
                Ok(handle) => gens.push(handle),
                Err(e) => report
                    .failures
                    .push(format!("generator {g} did not start: {e}")),
            }
        }
        if gens.is_empty() {
            report.error = Some("no generator thread started".to_string());
        }
        // This thread walks and cuts the chunks, and hands out those with a
        // recipe.
        let cpu0 = thread_cpu_secs();
        let mut dispatched = 0usize;
        for logs in log_rx.iter() {
            if quit() || gens.is_empty() {
                break;
            }
            report.windows += 1;
            let jobs = match catch_unwind(AssertUnwindSafe(|| builder.push(&logs))) {
                Ok(Ok(jobs)) => jobs,
                Ok(Err(e)) => {
                    report.error = Some(format!("the regeneration walk: {e}"));
                    break;
                }
                Err(_) => {
                    report.error = Some("the regeneration walk panicked".to_string());
                    break;
                }
            };
            for job in jobs {
                match slot(job.table).and_then(|t| wanted.get(&(t, job.index))) {
                    Some(&want) => {
                        if job_tx.send((job, want)).is_err() {
                            break;
                        }
                        dispatched += 1;
                    }
                    None => report.beyond += 1,
                }
            }
            if dispatched == wanted.len() {
                break;
            }
        }
        drop(log_rx);
        drop(job_tx);
        report.cycles = builder.cycles();
        report.state_bytes = builder.state_bytes();
        report.cpu[1] = cpu_since(cpu0);
        let mut gen_cpu = Some(0.0);
        for g in gens {
            let cpu = g.join().unwrap_or(None);
            gen_cpu = gen_cpu.zip(cpu).map(|(a, b)| a + b);
        }
        report.cpu[2] = gen_cpu;
        match exec.join() {
            Ok((run, cpu)) => {
                report.cpu[0] = cpu;
                if let Err(e) = run
                    && report.error.is_none()
                {
                    report.error = Some(e);
                }
            }
            Err(_) => report.error = Some("the executor thread panicked".to_string()),
        }
    });
    if stop.load(Ordering::Relaxed) && report.error.is_none() {
        report.error = Some("stopped by the prove".to_string());
    }
    report.regenerated = regenerated.into_inner().unwrap_or_else(|e| e.into_inner());
    report.mismatches = mismatches.into_inner().unwrap_or_else(|e| e.into_inner());
    report
        .failures
        .extend(failures.into_inner().unwrap_or_else(|e| e.into_inner()));
    report.wall = if report.regenerated.len() == wanted.len() {
        *last_ready.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        started.elapsed().as_secs_f64()
    };
    report
}

/// The shadow regenerator on a thread of its own (`regen-walk`), for a prove
/// that goes on beside it. Dropped, it stops the regenerator and joins it, so
/// no regenerator outlives its prove on any exit.
pub(crate) struct ShadowRun {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<ShadowReport>>,
    started: Instant,
    recipes: usize,
    /// Why the thread did not start, if it did not.
    spawn_error: Option<String>,
}

impl ShadowRun {
    /// [`run_shadow`] over the run of `elf_bytes` on `private_input`, executed
    /// `window` cycles at a time (phase A's windows), its chunks cut at
    /// `max_rows` and generated in `form` (phase A's), on
    /// [`regen_generators`] generators; its times are
    /// from now. `drop_one_op` is a test's slicer bug ([`RegenBuilder`]'s),
    /// `None` outside tests.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn(
        elf_bytes: Vec<u8>,
        private_input: Vec<u8>,
        max_rows: crate::tables::MaxRowsConfig,
        window: usize,
        recipes: Vec<Recipe>,
        form: TraceForm,
        drop_one_op: Option<StreamTable>,
    ) -> Self {
        let started = Instant::now();
        let stop = Arc::new(AtomicBool::new(false));
        let count = recipes.len();
        let stop_in = Arc::clone(&stop);
        let spawned = std::thread::Builder::new()
            .name("regen-walk".to_string())
            .spawn(move || {
                // The walker's CPU includes building its start state (the
                // image, the decode table).
                let cpu0 = thread_cpu_secs();
                let program = match Elf::load(&elf_bytes) {
                    Ok(program) => program,
                    Err(e) => {
                        let mut report = ShadowReport::new(recipes.len(), 0, 0);
                        report.error = Some(format!("the regenerator's ELF: {e}"));
                        return report;
                    }
                };
                match RegenBuilder::new(&program, &private_input, &max_rows) {
                    Ok(builder) => {
                        #[cfg(test)]
                        let builder = match drop_one_op {
                            Some(table) => builder.drop_one_op(table),
                            None => builder,
                        };
                        #[cfg(not(test))]
                        let _ = drop_one_op;
                        let setup = cpu_since(cpu0);
                        let mut report = run_shadow(
                            &program,
                            &private_input,
                            builder,
                            window,
                            &recipes,
                            regen_generators(),
                            form,
                            started,
                            &stop_in,
                        );
                        report.cpu[1] = report.cpu[1].zip(setup).map(|(walk, setup)| walk + setup);
                        report
                    }
                    Err(e) => {
                        let mut report = ShadowReport::new(recipes.len(), 0, 0);
                        report.error = Some(format!("the regenerator: {e}"));
                        report
                    }
                }
            });
        let (handle, spawn_error) = match spawned {
            Ok(handle) => (Some(handle), None),
            Err(e) => (None, Some(format!("the regenerator did not start: {e}"))),
        };
        Self {
            stop,
            handle,
            started,
            recipes: count,
            spawn_error,
        }
    }

    /// When it started: every time its report gives is from here.
    pub(crate) fn started(&self) -> Instant {
        self.started
    }

    /// Its report once done; a thread that did not start or that panicked is
    /// a report with the error.
    pub(crate) fn join(mut self) -> ShadowReport {
        let failed = |error: String| {
            let mut report = ShadowReport::new(self.recipes, 0, 0);
            report.error = Some(error);
            report
        };
        match self.handle.take() {
            Some(handle) => handle
                .join()
                .unwrap_or_else(|_| failed("the regenerator panicked".to_string())),
            None => failed(
                self.spawn_error
                    .take()
                    .unwrap_or_else(|| "the regenerator did not start".to_string()),
            ),
        }
    }
}

impl Drop for ShadowRun {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// When the regenerated chunks would have been needed by phase B's groups as
/// they ran: each group takes what it took (its measured span), in `order`,
/// and a group's chunks are needed when the group before it in that order
/// starts — phase B brings a group's columns back with the group before it,
/// whose argue uploads them. Lateness is a chunk's ready time (on phase B's
/// clock) less that need; with a serial consumer the stall the order would pay
/// is the largest lateness, at least 0. A chunk not regenerated, or
/// regenerated wrong, is missing, and with any missing there is no
/// would-wait.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Plan {
    pub(crate) would_wait: f64,
    /// The latest chunk, and how late it was (negative: early).
    pub(crate) worst: Option<(StreamTable, usize, f64)>,
    /// Chunks ready after they were needed.
    pub(crate) late: usize,
    /// Chunks in the plan, those never regenerated, and those whose group
    /// is not known.
    pub(crate) planned: usize,
    pub(crate) missing: usize,
    pub(crate) ungrouped: usize,
    /// Groups holding a streamed chunk, and the others.
    pub(crate) streamed_groups: usize,
    pub(crate) other_groups: usize,
    /// When the first streamed group's chunks are needed (seconds of phase B).
    pub(crate) head: f64,
}

/// The order of phase B's `groups` a [`Plan`] reads: as they ran, or with
/// every group that holds no streamed chunk first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanOrder {
    GroupOrder,
    RestFirst,
}

/// [`Plan`] for `recipes` regenerated as `report` says, under `order`:
/// `group_of` gives a recipe's group, `groups` each group's phase-B span
/// (start, end) in seconds of phase B, and phase B began `prove_offset`
/// seconds after the regenerator.
pub(crate) fn plan(
    recipes: &[Recipe],
    group_of: &dyn Fn(&Recipe) -> Option<usize>,
    report: &ShadowReport,
    groups: &[(f64, f64)],
    prove_offset: f64,
    order: PlanOrder,
) -> Plan {
    // A mismatched chunk would be refused, so it is never ready.
    let ready: std::collections::HashMap<(StreamTable, usize), f64> = report
        .regenerated
        .iter()
        .filter(|r| r.matched)
        .map(|r| ((r.table, r.index), r.ready - prove_offset))
        .collect();
    let mut streamed = vec![false; groups.len()];
    for recipe in recipes {
        if let Some(g) = group_of(recipe).filter(|&g| g < groups.len()) {
            streamed[g] = true;
        }
    }
    let sequence: Vec<usize> = match order {
        PlanOrder::GroupOrder => (0..groups.len()).collect(),
        PlanOrder::RestFirst => (0..groups.len())
            .filter(|&g| !streamed[g])
            .chain((0..groups.len()).filter(|&g| streamed[g]))
            .collect(),
    };
    // Each group's need: the start of the group before it in `sequence`.
    let mut need = vec![0.0f64; groups.len()];
    let mut at = 0.0f64;
    let mut previous_start = 0.0f64;
    for (p, &g) in sequence.iter().enumerate() {
        need[g] = if p == 0 { 0.0 } else { previous_start };
        previous_start = at;
        let (start, end) = groups[g];
        at += (end - start).max(0.0);
    }
    let head = sequence
        .iter()
        .find(|&&g| streamed[g])
        .map_or(0.0, |&g| need[g]);
    let (mut worst, mut late, mut missing, mut ungrouped, mut planned) =
        (None::<(StreamTable, usize, f64)>, 0, 0, 0, 0);
    for recipe in recipes.iter().filter(|r| r.packed.is_some()) {
        planned += 1;
        let Some(g) = group_of(recipe).filter(|&g| g < groups.len()) else {
            ungrouped += 1;
            continue;
        };
        let Some(&ready) = ready.get(&(recipe.table, recipe.index)) else {
            missing += 1;
            continue;
        };
        let lateness = ready - need[g];
        if lateness > 0.0 {
            late += 1;
        }
        if worst.is_none_or(|(_, _, w)| lateness > w) {
            worst = Some((recipe.table, recipe.index, lateness));
        }
    }
    Plan {
        would_wait: worst.map_or(0.0, |(_, _, w)| w.max(0.0)),
        worst,
        late,
        planned,
        missing,
        ungrouped,
        streamed_groups: streamed.iter().filter(|&&s| s).count(),
        other_groups: streamed.iter().filter(|&&s| !s).count(),
        head,
    }
}

impl Plan {
    /// The `BLOCK REGEN plan` line, with the regenerator's CPU over phase B.
    pub(crate) fn line(
        &self,
        order: PlanOrder,
        report: &ShadowReport,
        prove: f64,
        prove_offset: f64,
    ) -> String {
        let cores = report
            .cpu_total()
            .filter(|_| prove > 0.0)
            .map_or("n/a".to_string(), |cpu| format!("{:.2}", cpu / prove));
        format!(
            "BLOCK REGEN plan ({}): {} streamed chunks in {} groups after {} other groups (first \
             needed at {:.2} s of phase B) · would-wait {}{} · late {} · missing {} · ungrouped {} \
             · regen CPU {} s = {cores} cores over phase B ({prove:.2} s, starting {prove_offset:.2} \
             s after the regenerator)",
            match order {
                PlanOrder::GroupOrder => "group order",
                PlanOrder::RestFirst => "rest first",
            },
            self.planned,
            self.streamed_groups,
            match order {
                PlanOrder::GroupOrder => "or between the".to_string(),
                PlanOrder::RestFirst => format!("{}", self.other_groups),
            },
            self.head,
            if self.missing > 0 || self.ungrouped > 0 {
                "n/a".to_string()
            } else {
                format!("{:.3} s", self.would_wait)
            },
            self.worst.map_or(String::new(), |(t, i, w)| format!(
                " (latest {t:?}[{i}] at {w:+.3} s)"
            )),
            self.late,
            self.missing,
            self.ungrouped,
            report
                .cpu_total()
                .map_or("n/a".to_string(), |c| format!("{c:.1}")),
        )
    }
}

/// The `BLOCK REGEN recorded` line: what phase A recorded against the
/// streamed class (`streamed` chunks of `streamed_cells` cells).
pub(crate) fn recorded_line(
    recipes: &[Recipe],
    stray: usize,
    streamed: usize,
    streamed_cells: u64,
) -> String {
    let digested = recipes.iter().filter(|r| r.packed.is_some()).count();
    let cells: u64 = recipes.iter().filter_map(Recipe::cells).sum();
    let spans: Vec<usize> = recipes
        .iter()
        .filter_map(|r| Some(r.last_window + 1 - r.first?.0))
        .collect();
    format!(
        "BLOCK REGEN recorded: {} streamed chunks of {streamed} · {digested} digested · {stray} \
         stray digests · {:.3} G cells (the streamed class {:.3} G) · windows spanned mean {:.2} \
         max {}",
        recipes.len(),
        cells as f64 / 1e9,
        streamed_cells as f64 / 1e9,
        spans.iter().sum::<usize>() as f64 / spans.len().max(1) as f64,
        spans.iter().max().copied().unwrap_or(0),
    )
}

/// Which streamed chunk a table is.
pub(crate) type StreamKey = (StreamTable, usize);

/// A generator alive while held (unwinding included).
struct Alive<'a>(&'a AtomicUsize);

impl Drop for Alive<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A job and the slot it fills: dropped undeposited (a generator that
/// panicked outside its catch, a channel torn down), it fails its slot (R10).
struct JobGuard {
    job: Option<ChunkJob>,
    slot: RegenSlot,
    settled: bool,
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        if !self.settled {
            self.slot.fail("its generator stopped before depositing it");
        }
    }
}

/// What the live regenerator did.
#[derive(Debug, Default)]
pub(crate) struct LiveReport {
    pub(crate) dropped: usize,
    pub(crate) deposited: usize,
    pub(crate) mismatches: usize,
    /// Deposits refused because the window had closed.
    pub(crate) closed: usize,
    pub(crate) failures: Vec<String>,
    /// Dropped chunks the slicer did not cut before a higher rank, failed at
    /// once (R10).
    pub(crate) skipped: usize,
    /// Chunks cut that were not dropped, not generated.
    pub(crate) beyond: usize,
    pub(crate) windows: usize,
    pub(crate) cycles: usize,
    pub(crate) bytes: u64,
    pub(crate) first_ready: Option<f64>,
    pub(crate) last_ready: Option<f64>,
    pub(crate) wall: f64,
    /// Thread CPU: the executor, the walker (with its start state), the
    /// generators summed (Linux only).
    pub(crate) cpu: [Option<f64>; 3],
    pub(crate) generators: usize,
    pub(crate) error: Option<String>,
    pub(crate) state_bytes: usize,
    /// The `BLOCK REGEN window pacer` line, once the run is joined.
    pub(crate) pacer: Option<String>,
}

impl LiveReport {
    pub(crate) fn cpu_total(&self) -> Option<f64> {
        Some(self.cpu[0]? + self.cpu[1]? + self.cpu[2]?)
    }

    /// The `BLOCK REGEN live` line.
    pub(crate) fn line(&self) -> String {
        let secs = |s: Option<f64>| s.map_or("n/a".to_string(), |s| format!("{s:.1}"));
        format!(
            "BLOCK REGEN live: {} of {} dropped chunks deposited · {} mismatches · {} failed · {} \
             skipped (not cut in rank order) · {} refused (window closed) · {} not dropped \
             (skipped) · {} windows walked ({:.2} M cycles) · {:.2} GiB packed · ready from {} s \
             to {} s · wall {:.2} s · CPU exec {} · walk {} · {} generators {} = {} s · walk state \
             {:.2} GiB{}",
            self.deposited,
            self.dropped,
            self.mismatches,
            self.failures.len(),
            self.skipped,
            self.closed,
            self.beyond,
            self.windows,
            self.cycles as f64 / 1e6,
            self.bytes as f64 / GIB,
            secs(self.first_ready),
            secs(self.last_ready),
            self.wall,
            secs(self.cpu[0]),
            secs(self.cpu[1]),
            self.generators,
            secs(self.cpu[2]),
            secs(self.cpu_total()),
            self.state_bytes as f64 / GIB,
            self.error
                .as_ref()
                .map_or(String::new(), |e| format!(" · stopped: {e}")),
        )
    }
}

/// A test's faults in the live regenerator's exits and deposits (R2/R10):
/// each makes one of them happen, so a test can check that no slot is left
/// waiting and nothing wrong is proved. All off outside tests.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct LiveFaults {
    /// The walk fails at this window.
    pub(crate) walk_error_at: Option<usize>,
    /// The generator that takes the job of this rank panics outside its
    /// catch.
    pub(crate) generator_panics_at_rank: Option<u64>,
    /// The slicer never hands out this rank's chunk.
    pub(crate) skip_rank: Option<u64>,
    /// The chunk of this rank is deposited with one packed bit flipped.
    pub(crate) bend_rank: Option<u64>,
    /// The window checks deposits on their shape alone (the digest off), so
    /// a bent deposit reaches the kept tree's check.
    pub(crate) digest_off: bool,
}

/// The live regenerator (D-REGEN §2.3, sequential form): `builder` walks the
/// run of `program` on `private_input`, executed `window_cycles` cycles at a
/// time on a thread of its own; every chunk it cuts that was dropped is
/// generated in `form`, packed if it is not, and deposited into its slot on
/// one of `generators` threads, in rank order of dispatch. Never panics; every
/// exit leaves no slot waiting.
///
/// The ranks are phase A's hand-out order, window by window, so the windows
/// must be phase A's: a rank the slicer cuts after a higher one is failed — its
/// table refused, never waited on (R10).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_live(
    program: &Elf,
    private_input: &[u8],
    builder: RegenBuilder,
    window_cycles: usize,
    window: Arc<RegenWindow>,
    producer: RegenProducer,
    dropped: Vec<(StreamKey, RegenSlot)>,
    generators: usize,
    form: TraceForm,
    started: Instant,
    faults: LiveFaults,
) -> LiveReport {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc;
    let mut builder = builder;
    let mut report = LiveReport {
        dropped: dropped.len(),
        generators,
        ..LiveReport::default()
    };
    #[cfg(test)]
    if faults.digest_off {
        window.set_verify(false);
    }
    // Position of each dropped chunk in rank order.
    let position: BTreeMap<(usize, usize), usize> = dropped
        .iter()
        .enumerate()
        .filter_map(|(i, ((table, index), _))| Some(((slot(*table)?, *index), i)))
        .collect();
    let mut settled = vec![false; dropped.len()];
    let fail_from = |settled: &mut [bool], from: usize, upto: usize, why: &str| -> usize {
        let mut n = 0;
        for i in from..upto {
            if !settled[i] {
                dropped[i].1.fail(why);
                settled[i] = true;
                n += 1;
            }
        }
        n
    };
    let deposited = AtomicUsize::new(0);
    let mismatches = AtomicUsize::new(0);
    let closed = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    let ready = Mutex::new((None::<f64>, None::<f64>, 0u64));
    let generators = generators.max(1);
    let (job_tx, job_rx) = mpsc::sync_channel::<JobGuard>(2 * generators);
    let job_rx = Mutex::new(job_rx);
    // Generators alive: when none is, the walker stops handing out (a full
    // queue would otherwise hold it forever).
    let alive = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let (log_tx, log_rx) = mpsc::sync_channel::<Vec<executor::vm::logs::Log>>(2);
        let window_ref = &window;
        let exec = std::thread::Builder::new()
            .name("regen-exec".to_string())
            .spawn_scoped(s, move || {
                let cpu0 = thread_cpu_secs();
                let run = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
                    let mut executor = Executor::new(program, private_input.to_vec())
                        .map_err(|e| format!("the executor: {e}"))?;
                    while let Some(logs) = executor
                        .resume_with_limit(window_cycles)
                        .map_err(|e| format!("the execution: {e}"))?
                    {
                        if window_ref.is_closed() || log_tx.send(logs.to_vec()).is_err() {
                            break;
                        }
                    }
                    Ok(())
                }))
                .unwrap_or_else(|_| Err("the executor panicked".to_string()));
                (run, cpu_since(cpu0))
            });
        let exec = match exec {
            Ok(exec) => Some(exec),
            Err(e) => {
                report.error = Some(format!("the executor thread did not start: {e}"));
                None
            }
        };
        let mut gens = Vec::with_capacity(generators);
        if exec.is_some() {
            for g in 0..generators {
                let Some(token) = window.producer() else {
                    break;
                };
                let (job_rx, deposited, mismatches, closed, failures, ready, alive) = (
                    &job_rx,
                    &deposited,
                    &mismatches,
                    &closed,
                    &failures,
                    &ready,
                    &alive,
                );
                alive.fetch_add(1, Ordering::SeqCst);
                let spawned = std::thread::Builder::new()
                    .name(format!("regen-gen-{g}"))
                    .spawn_scoped(s, move || {
                        let _token = token;
                        let _alive = Alive(alive);
                        let cpu0 = thread_cpu_secs();
                        loop {
                            let next = job_rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                            let Ok(mut guard) = next else {
                                break;
                            };
                            let Some(job) = guard.job.take() else {
                                continue;
                            };
                            if faults.generator_panics_at_rank == Some(guard.slot.rank()) {
                                panic!("a generator dies outside its catch (a test's fault)");
                            }
                            let (table, index) = (job.table, job.index);
                            // A chunk dropped as its records is rebuilt as
                            // them too: their digest checks its deposit.
                            let as_records = guard.slot.is_records();
                            let built = catch_unwind(AssertUnwindSafe(|| {
                                let (records, chunk) = job.regenerate(form, as_records);
                                let mut trace = chunk.trace;
                                if trace.narrow_main().is_none() {
                                    trace.pack_main_narrow();
                                }
                                // Moved out, not copied.
                                trace.take_narrow_main().map(|packed| (records, packed))
                            }));
                            let (records, packed) = match built {
                                Ok(Some(built)) => built,
                                Ok(None) => {
                                    let why =
                                        format!("{table:?}[{index}]: the columns did not pack");
                                    guard.slot.fail(&why);
                                    guard.settled = true;
                                    failures.lock().unwrap_or_else(|e| e.into_inner()).push(why);
                                    continue;
                                }
                                Err(_) => {
                                    let why = format!("{table:?}[{index}]: generation panicked");
                                    guard.slot.fail(&why);
                                    guard.settled = true;
                                    failures.lock().unwrap_or_else(|e| e.into_inner()).push(why);
                                    continue;
                                }
                            };
                            let packed = if faults.bend_rank == Some(guard.slot.rank()) {
                                bend(packed)
                            } else {
                                packed
                            };
                            let bytes = packed.data().len() as u64;
                            let out = match (guard.slot.is_records(), records) {
                                (false, _) => guard.slot.deposit(packed),
                                (true, Some(digest)) => guard.slot.deposit_checked(packed, digest),
                                (true, None) => {
                                    let why = format!(
                                        "{table:?}[{index}]: dropped as records, not rebuilt as them"
                                    );
                                    guard.slot.fail(&why);
                                    Err(RegenError::Failed(why))
                                }
                            };
                            // Deposited, refused or closed: the slot is settled
                            // either way (a closed window settles every waiter).
                            guard.settled = true;
                            match out {
                                Ok(()) => {
                                    deposited.fetch_add(1, Ordering::Relaxed);
                                    let at = started.elapsed().as_secs_f64();
                                    let mut r = ready.lock().unwrap_or_else(|e| e.into_inner());
                                    r.0 = Some(r.0.map_or(at, |f: f64| f.min(at)));
                                    r.1 = Some(r.1.map_or(at, |l: f64| l.max(at)));
                                    r.2 += bytes;
                                }
                                Err(RegenError::Mismatch) => {
                                    mismatches.fetch_add(1, Ordering::Relaxed);
                                }
                                // Keep draining (R3): the walker may be waiting
                                // on a full queue.
                                Err(RegenError::Closed(_)) => {
                                    closed.fetch_add(1, Ordering::Relaxed);
                                }
                                Err(RegenError::Failed(why)) => {
                                    failures
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .push(format!("{table:?}[{index}]: {why}"));
                                }
                            }
                        }
                        cpu_since(cpu0)
                    });
                match spawned {
                    Ok(handle) => gens.push(handle),
                    Err(e) => {
                        alive.fetch_sub(1, Ordering::SeqCst);
                        report
                            .failures
                            .push(format!("generator {g} did not start: {e}"));
                    }
                }
            }
        }
        // This thread walks and cuts, and hands out the dropped chunks in rank
        // order; a dropped chunk not cut before a higher rank is failed at once
        // (R10).
        let cpu0 = thread_cpu_secs();
        let mut next = 0usize;
        let mut stop: Option<String> = None;
        if gens.is_empty() {
            stop = Some(
                report
                    .error
                    .clone()
                    .unwrap_or_else(|| "no generator started".to_string()),
            );
        } else {
            for logs in log_rx.iter() {
                if window.is_closed() {
                    stop = Some("the window closed".to_string());
                    break;
                }
                if faults.walk_error_at == Some(report.windows) {
                    stop = Some("the regeneration walk failed (a test's fault)".to_string());
                    break;
                }
                report.windows += 1;
                let jobs = match catch_unwind(AssertUnwindSafe(|| builder.push_owned(logs))) {
                    Ok(Ok(jobs)) => jobs,
                    Ok(Err(e)) => {
                        stop = Some(format!("the regeneration walk: {e}"));
                        break;
                    }
                    Err(_) => {
                        stop = Some("the regeneration walk panicked".to_string());
                        break;
                    }
                };
                // The window's dropped chunks in rank order: within a window
                // the order is the slicer's own, so only the windows must be
                // phase A's.
                let mut cut: Vec<(usize, ChunkJob)> = Vec::with_capacity(jobs.len());
                for job in jobs {
                    match slot(job.table).and_then(|t| position.get(&(t, job.index))) {
                        Some(&pos) => cut.push((pos, job)),
                        None => report.beyond += 1,
                    }
                }
                cut.sort_by_key(|&(pos, _)| pos);
                for (pos, job) in cut {
                    if faults.skip_rank == Some(dropped[pos].1.rank()) {
                        continue;
                    }
                    if pos < next || settled[pos] {
                        continue;
                    }
                    report.skipped += fail_from(
                        &mut settled,
                        next,
                        pos,
                        "the slicer did not cut it before a higher rank",
                    );
                    settled[pos] = true;
                    next = pos + 1;
                    let mut guard = JobGuard {
                        job: Some(job),
                        slot: dropped[pos].1.clone(),
                        settled: false,
                    };
                    // A job that cannot be handed out is dropped, and its
                    // guard fails its slot.
                    loop {
                        match job_tx.try_send(guard) {
                            Ok(()) => break,
                            Err(mpsc::TrySendError::Full(back)) => {
                                if alive.load(Ordering::SeqCst) == 0 {
                                    drop(back);
                                    stop = Some("every generator stopped".to_string());
                                    break;
                                }
                                guard = back;
                                std::thread::sleep(std::time::Duration::from_millis(2));
                            }
                            Err(mpsc::TrySendError::Disconnected(back)) => {
                                drop(back);
                                stop = Some("the generators stopped".to_string());
                                break;
                            }
                        }
                    }
                    if stop.is_some() {
                        break;
                    }
                }
                if stop.is_some() || next == dropped.len() {
                    break;
                }
            }
        }
        // Every exit: what was not handed out fails, with why (R2).
        let why = stop
            .clone()
            .unwrap_or_else(|| "the run ended before its chunk was cut".to_string());
        let unsent = fail_from(&mut settled, next, dropped.len(), &why);
        report.skipped += unsent;
        match stop {
            Some(stop) if stop != "the window closed" => {
                report.error.get_or_insert(stop);
            }
            None if unsent > 0 => {
                report.error.get_or_insert(why);
            }
            _ => {}
        }
        drop(log_rx);
        drop(job_tx);
        drop(producer);
        report.cycles = builder.cycles();
        report.state_bytes = builder.state_bytes();
        report.cpu[1] = cpu_since(cpu0);
        let mut gen_cpu = Some(0.0);
        for g in gens {
            let cpu = g.join().unwrap_or_else(|_| {
                failures
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push("a generator panicked".to_string());
                None
            });
            gen_cpu = gen_cpu.zip(cpu).map(|(a, b)| a + b);
        }
        // Jobs no generator took (every one stopped): their guards fail their
        // slots now, not when this function returns.
        while let Ok(guard) = job_rx.lock().unwrap_or_else(|e| e.into_inner()).try_recv() {
            drop(guard);
        }
        report.cpu[2] = gen_cpu;
        if let Some(exec) = exec {
            match exec.join() {
                Ok((run, cpu)) => {
                    report.cpu[0] = cpu;
                    if let Err(e) = run {
                        report.error.get_or_insert(e);
                    }
                }
                Err(_) => {
                    report
                        .error
                        .get_or_insert("the executor thread panicked".to_string());
                }
            }
        }
    });
    report.deposited = deposited.into_inner();
    report.mismatches = mismatches.into_inner();
    report.closed = closed.into_inner();
    report
        .failures
        .extend(failures.into_inner().unwrap_or_else(|e| e.into_inner()));
    let (first, last, bytes) = ready.into_inner().unwrap_or_else(|e| e.into_inner());
    report.first_ready = first;
    report.last_ready = last;
    report.bytes = bytes;
    report.wall = started.elapsed().as_secs_f64();
    report
}

/// `packed` with the low bit of its first byte flipped: a wrong word of the
/// same shape (a test's fault).
fn bend(packed: multilinear::narrow::NarrowColumns) -> multilinear::narrow::NarrowColumns {
    let (rows, widths, mut data) = packed.into_parts();
    if let Some(b) = data.first_mut() {
        *b ^= 1;
    }
    multilinear::narrow::NarrowColumns::from_parts(rows, widths, data)
        .expect("one bit flipped keeps the shape")
}

/// The live regenerator on a thread of its own (`regen-walk`), for the phase
/// B beside it. Dropped — the prove returned, refused or unwound — it closes
/// the window, so a regenerator waiting to deposit for takers that are gone
/// returns, and joins it (R4): no regenerator outlives its prove.
pub(crate) struct LiveRun {
    window: Arc<RegenWindow>,
    handle: Option<std::thread::JoinHandle<LiveReport>>,
    /// The adaptive window's pacer ([`AheadPolicy::Adaptive`]).
    pacer: Option<std::thread::JoinHandle<PacerReport>>,
    policy: AheadPolicy,
    started: Instant,
    dropped: usize,
    spawn_error: Option<String>,
}

impl LiveRun {
    /// [`run_live`] over the run of `elf_bytes` on `private_input`, executed
    /// `window_cycles` at a time (phase A's windows), its chunks cut at
    /// `max_rows` and generated in `form` (phase A's), on
    /// [`regen_generators`] generators, depositing
    /// `dropped` into `window`, which `policy` sizes; its times are from now.
    /// A regenerator that cannot start drops `producer`, so every slot fails
    /// at once.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn(
        elf_bytes: Vec<u8>,
        private_input: Vec<u8>,
        max_rows: crate::tables::MaxRowsConfig,
        window_cycles: usize,
        window: Arc<RegenWindow>,
        producer: RegenProducer,
        dropped: Vec<(StreamKey, RegenSlot)>,
        form: TraceForm,
        faults: LiveFaults,
        policy: AheadPolicy,
        gate: Option<Arc<AtomicBool>>,
    ) -> Self {
        let started = Instant::now();
        // Before phase B (a `gate` not yet open) the early pacer sizes the
        // window ([`EarlyStart`]).
        if gate.is_none() {
            window.set_ahead(policy.initial());
        }
        let pacer = (policy == AheadPolicy::Adaptive)
            .then(|| {
                let window = Arc::clone(&window);
                std::thread::Builder::new()
                    .name("regen-pacer".to_string())
                    .spawn(move || pace(&window, gate.as_deref()))
                    .ok()
            })
            .flatten();
        let count = dropped.len();
        let window_in = Arc::clone(&window);
        let spawned = std::thread::Builder::new()
            .name("regen-walk".to_string())
            .spawn(move || {
                let cpu0 = thread_cpu_secs();
                let failed = |why: String, dropped: &[(StreamKey, RegenSlot)]| {
                    for (_, slot) in dropped {
                        slot.fail(&why);
                    }
                    LiveReport {
                        dropped: dropped.len(),
                        skipped: dropped.len(),
                        error: Some(why),
                        ..LiveReport::default()
                    }
                };
                let program = match Elf::load(&elf_bytes) {
                    Ok(program) => program,
                    Err(e) => return failed(format!("the regenerator's ELF: {e}"), &dropped),
                };
                // A CPU chunk dropped as its logs is checked by them: the
                // walk keeps each window's logs for its chunks.
                let cpu_logs = dropped
                    .iter()
                    .any(|((table, _), slot)| *table == StreamTable::Cpu && slot.is_records());
                match RegenBuilder::new(&program, &private_input, &max_rows)
                    .and_then(|b| if cpu_logs { b.keep_cpu_logs() } else { Ok(b) })
                {
                    Ok(builder) => {
                        let setup = cpu_since(cpu0);
                        let mut report = run_live(
                            &program,
                            &private_input,
                            builder,
                            window_cycles,
                            window_in,
                            producer,
                            dropped,
                            regen_generators(),
                            form,
                            started,
                            faults,
                        );
                        report.cpu[1] = report.cpu[1].zip(setup).map(|(walk, setup)| walk + setup);
                        report
                    }
                    Err(e) => failed(format!("the regenerator: {e}"), &dropped),
                }
            });
        let (handle, spawn_error) = match spawned {
            Ok(handle) => (Some(handle), None),
            // The closure went with the failed spawn, its producer with it:
            // every slot has failed.
            Err(e) => (None, Some(format!("the regenerator did not start: {e}"))),
        };
        Self {
            window,
            handle,
            pacer,
            policy,
            started,
            dropped: count,
            spawn_error,
        }
    }

    /// When it started: every time its report gives is from here.
    pub(crate) fn started(&self) -> Instant {
        self.started
    }

    /// Its report once the prove is done (the window closed first, so it
    /// returns); a thread that did not start or that panicked is a report
    /// with the error.
    pub(crate) fn join(mut self) -> LiveReport {
        self.window.close("the block's prove ended");
        let failed = |error: String| LiveReport {
            dropped: self.dropped,
            error: Some(error),
            ..LiveReport::default()
        };
        let mut report = match self.handle.take() {
            Some(handle) => handle
                .join()
                .unwrap_or_else(|_| failed("the regenerator panicked".to_string())),
            None => failed(
                self.spawn_error
                    .take()
                    .unwrap_or_else(|| "the regenerator did not start".to_string()),
            ),
        };
        let paced = self.pacer.take().and_then(|pacer| pacer.join().ok());
        report.pacer = Some(pacer_line(self.policy, paced.as_ref()));
        report
    }
}

impl Drop for LiveRun {
    fn drop(&mut self) {
        self.window.close("the block's prove ended");
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        if let Some(pacer) = self.pacer.take() {
            let _ = pacer.join();
        }
    }
}

/// What the rest's regenerator did ([`RestRun`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct RestReport {
    pub(crate) dropped: usize,
    pub(crate) deposited: usize,
    pub(crate) mismatches: usize,
    /// Deposits refused because the window had closed.
    pub(crate) closed: usize,
    pub(crate) failures: Vec<String>,
    /// Tables built again, by family (KECCAK_RND, LT).
    pub(crate) built: [usize; 2],
    pub(crate) bytes: u64,
    pub(crate) first_ready: Option<f64>,
    pub(crate) last_ready: Option<f64>,
    pub(crate) wall: f64,
    /// The generators' thread CPU summed (Linux only).
    pub(crate) cpu: Option<f64>,
    pub(crate) generators: usize,
    pub(crate) error: Option<String>,
}

impl RestReport {
    /// The `BLOCK REGEN rest` line.
    pub(crate) fn line(&self) -> String {
        let secs = |s: Option<f64>| s.map_or("n/a".to_string(), |s| format!("{s:.1}"));
        format!(
            "BLOCK REGEN rest: {} of {} dropped tables deposited · {} mismatches · {} failed · {} \
             refused (window closed) · KECCAK_RND {} · LT {} built again · {:.2} GiB packed · \
             ready from {} s to {} s · wall {:.2} s · {} generators CPU {} s{}",
            self.deposited,
            self.dropped,
            self.mismatches,
            self.failures.len(),
            self.closed,
            self.built[0],
            self.built[1],
            self.bytes as f64 / GIB,
            secs(self.first_ready),
            secs(self.last_ready),
            self.wall,
            self.generators,
            secs(self.cpu),
            self.error
                .as_ref()
                .map_or(String::new(), |e| format!(" · stopped: {e}")),
        )
    }
}

/// One table the rest's regenerator builds: its place among the rest's
/// dropped tables, its rank (block index), its slot and its job.
type RestWork = (u64, u64, RegenSlot, crate::tables::trace_builder::RegenJob);

/// The rest's regenerator (D-WHIR-NODISK N3) on threads of its own, for the
/// phase B beside it: KECCAK_RND's and LT's dropped tables built again from the
/// lists the finish kept ([`RestRegen`]), on `generators` threads taking them in
/// rank order, each deposited into its slot (digest-checked: another table
/// fails its slot). A family's list goes once its jobs have run. Dropped — the
/// prove returned, refused or unwound — it closes the window and joins.
pub(crate) struct RestRun {
    window: Arc<RegenWindow>,
    handle: Option<std::thread::JoinHandle<RestReport>>,
    dropped: usize,
    spawn_error: Option<String>,
}

impl RestRun {
    /// The regenerator over `regen`, depositing `dropped` (each a rank, the
    /// block index `blocks` gives a family's table, and its slot) into
    /// `window`; `producer` holds the window's slots open until it ends.
    /// `faults` name a table by its place among the dropped ones, in rank
    /// order.
    pub(crate) fn spawn(
        mut regen: RestRegen,
        blocks: std::collections::HashMap<(RegenFamily, usize), usize>,
        window: Arc<RegenWindow>,
        producer: RegenProducer,
        dropped: Vec<(u64, RegenSlot)>,
        generators: usize,
        faults: LiveFaults,
    ) -> Self {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let count = dropped.len();
        let started = Instant::now();
        let spawned = std::thread::Builder::new()
            .name("regen-rest".to_string())
            .spawn(move || {
                let mut slots: std::collections::HashMap<u64, RegenSlot> =
                    dropped.into_iter().collect();
                let mut report = RestReport {
                    dropped: count,
                    generators,
                    ..RestReport::default()
                };
                // The work, in rank order: each family in AIR order, each table
                // in the family's order (the rest's block indices ascend so).
                let mut work: Vec<RestWork> = Vec::new();
                let mut built = [0usize; 2];
                for (f, family) in RegenFamily::ALL.into_iter().enumerate() {
                    let jobs = match regen.take(family) {
                        Ok(jobs) => jobs,
                        Err(e) => {
                            report.error = Some(format!("{e:?}"));
                            break;
                        }
                    };
                    for (j, job) in jobs.into_iter().enumerate() {
                        let Some(job) = job else { continue };
                        let Some(slot) = blocks
                            .get(&(family, j))
                            .and_then(|&t| slots.remove(&(t as u64)).map(|slot| (t as u64, slot)))
                        else {
                            continue;
                        };
                        built[f] += 1;
                        work.push((0, slot.0, slot.1, job));
                    }
                }
                work.sort_by_key(|(_, _, slot, _)| slot.order_key());
                for (k, item) in work.iter_mut().enumerate() {
                    item.0 = k as u64;
                }
                // A dropped table no job builds is failed now, as is every one
                // after a stop.
                for (rank, slot) in slots.drain() {
                    let why = format!("rest table {rank} has no job to build it again");
                    slot.fail(&why);
                    report.failures.push(why);
                }
                if let Some(why) = report.error.clone() {
                    for (_, _, slot, _) in &work {
                        slot.fail(&why);
                    }
                    drop(producer);
                    report.wall = started.elapsed().as_secs_f64();
                    return report;
                }
                report.built = built;
                let queue = Mutex::new(std::collections::VecDeque::from(work));
                let deposited = AtomicUsize::new(0);
                let mismatches = AtomicUsize::new(0);
                let closed = AtomicUsize::new(0);
                let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
                let ready: Mutex<(Option<f64>, Option<f64>, u64)> = Mutex::new((None, None, 0));
                let cpu: Mutex<Option<f64>> = Mutex::new(Some(0.0));
                std::thread::scope(|scope| {
                    for _ in 0..generators.max(1) {
                        scope.spawn(|| {
                            let cpu0 = thread_cpu_secs();
                            loop {
                                // FIFO: ranks go out in order, so the window's
                                // frontier is always a table some thread builds.
                                let next =
                                    queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                                let Some((k, rank, slot, job)) = next else {
                                    break;
                                };
                                let fail = |why: String| {
                                    slot.fail(&why);
                                    failures.lock().unwrap_or_else(|e| e.into_inner()).push(why);
                                };
                                if faults.skip_rank == Some(k) {
                                    fail(format!("rest table {rank}: skipped (a test's fault)"));
                                    continue;
                                }
                                let built = catch_unwind(AssertUnwindSafe(|| {
                                    if faults.generator_panics_at_rank == Some(k) {
                                        panic!(
                                            "a test's fault: the rest's generator panics at {rank}"
                                        );
                                    }
                                    job()
                                }));
                                let mut table = match built {
                                    Ok(Ok(table)) => table,
                                    Ok(Err(e)) => {
                                        fail(format!("rest table {rank}: {e:?}"));
                                        continue;
                                    }
                                    Err(_) => {
                                        fail(format!("rest table {rank}: its generator panicked"));
                                        continue;
                                    }
                                };
                                let Some(packed) = table.take_narrow_main() else {
                                    fail(format!(
                                        "rest table {rank}: built without packed columns"
                                    ));
                                    continue;
                                };
                                let packed = if faults.bend_rank == Some(k) {
                                    bend(packed)
                                } else {
                                    packed
                                };
                                let bytes = packed.data().len() as u64;
                                match slot.deposit(packed) {
                                    Ok(()) => {
                                        deposited.fetch_add(1, Ordering::Relaxed);
                                        let at = started.elapsed().as_secs_f64();
                                        let mut r = ready.lock().unwrap_or_else(|e| e.into_inner());
                                        r.0 = Some(r.0.map_or(at, |a| a.min(at)));
                                        r.1 = Some(r.1.map_or(at, |a| a.max(at)));
                                        r.2 += bytes;
                                    }
                                    Err(RegenError::Mismatch) => {
                                        mismatches.fetch_add(1, Ordering::Relaxed);
                                    }
                                    Err(RegenError::Closed(_)) => {
                                        closed.fetch_add(1, Ordering::Relaxed);
                                    }
                                    Err(e) => {
                                        failures
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .push(format!("rest table {rank}: {e}"));
                                    }
                                }
                            }
                            let spent = cpu_since(cpu0);
                            let mut total = cpu.lock().unwrap_or_else(|e| e.into_inner());
                            *total = total.zip(spent).map(|(a, b)| a + b);
                        });
                    }
                });
                drop(producer);
                report.deposited = deposited.into_inner();
                report.mismatches = mismatches.into_inner();
                report.closed = closed.into_inner();
                report
                    .failures
                    .extend(failures.into_inner().unwrap_or_else(|e| e.into_inner()));
                let (first, last, bytes) = ready.into_inner().unwrap_or_else(|e| e.into_inner());
                report.first_ready = first;
                report.last_ready = last;
                report.bytes = bytes;
                report.cpu = cpu.into_inner().unwrap_or_else(|e| e.into_inner());
                report.wall = started.elapsed().as_secs_f64();
                report
            });
        let (handle, spawn_error) = match spawned {
            Ok(handle) => (Some(handle), None),
            // The closure went with the failed spawn, its producer with it:
            // every slot has failed.
            Err(e) => (
                None,
                Some(format!("the rest's regenerator did not start: {e}")),
            ),
        };
        Self {
            window,
            handle,
            dropped: count,
            spawn_error,
        }
    }

    /// Its report once the prove is done (the window closed first, so it
    /// returns).
    pub(crate) fn join(mut self) -> RestReport {
        self.window.close("the block's prove ended");
        match self.handle.take() {
            Some(handle) => handle.join().unwrap_or_else(|_| RestReport {
                dropped: self.dropped,
                error: Some("the rest's regenerator panicked".to_string()),
                ..RestReport::default()
            }),
            None => RestReport {
                dropped: self.dropped,
                error: Some(
                    self.spawn_error
                        .take()
                        .unwrap_or_else(|| "the rest's regenerator did not start".to_string()),
                ),
                ..RestReport::default()
            },
        }
    }
}

impl Drop for RestRun {
    fn drop(&mut self) {
        self.window.close("the block's prove ended");
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The `BLOCK REGEN head start` line (N4c): how long before phase B the
/// streamed chunks' regenerator started (once their fates were known), how
/// long before phase B its thread was there (`spawned`), how long the fates
/// kept it waiting, and what its window held before phase B; or none.
pub(crate) fn head_start_line(
    head_start: Option<f64>,
    spawned: Option<f64>,
    streamed_waited: Option<f64>,
    pace: Option<EarlyPace>,
) -> String {
    match head_start {
        Some(secs) => format!(
            "BLOCK REGEN head start: {secs:.2} s before phase B (the streamed chunks' regenerator \
             started when their fates were known, its thread {:.2} s before phase B; the rest's \
             with phase B) · streamed chunks' fates awaited {:.2} s · its window sized by the \
             host's room until phase B: most {:.2} GiB, {} readings",
            spawned.unwrap_or(secs),
            streamed_waited.unwrap_or(0.0),
            pace.map_or(0, |p| p.most) as f64 / GIB,
            pace.map_or(0, |p| p.readings),
        ),
        None => "BLOCK REGEN head start: none (the regenerators started with phase B)".to_string(),
    }
}

/// The streamed chunks' window size before phase B (N4c), from the process's
/// resident sets and the bytes it holds deposited (`parked`): the room under
/// the run's peak less [`AHEAD_MARGIN`], as N2b's pacer reads it but with no
/// floor, at most its size in phase B (`cap`). So filling it ahead of phase B
/// never lifts the run's peak; with no room it admits only its frontier.
pub(crate) fn early_ahead(hwm: u64, rss: u64, parked: u64, cap: u64) -> u64 {
    hwm.saturating_sub(rss.saturating_sub(parked))
        .saturating_sub(AHEAD_MARGIN)
        .min(cap)
}

/// What the early pacer saw ([`EarlyStart`]): its readings and the most the
/// window was given before phase B.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EarlyPace {
    pub(crate) readings: usize,
    pub(crate) most: u64,
}

/// One early reading's window size: nothing to set while the finish still
/// runs (`paced` unset: the window keeps its frontier, so the regenerator does
/// not rebuild beside the finish) or with no reading (no `/proc`); after the
/// finish, [`early_ahead`]'s size (at most `cap`), moved from `now` in whole
/// [`PACE_STEP`]s ([`paced_ahead`]).
pub(crate) fn early_step(
    paced: bool,
    now: u64,
    reading: Option<(u64, u64)>,
    parked: u64,
    cap: u64,
) -> Option<u64> {
    let (hwm, rss) = reading.filter(|_| paced)?;
    Some(paced_ahead(now, early_ahead(hwm, rss, parked, cap)).min(cap))
}

/// Until phase B starts (`gate`) or the window closes: every [`PACE`] the
/// window takes [`early_step`]'s size, its frontier until the finish has ended
/// (`paced`). When phase B starts it takes the size it starts phase B with
/// (`open`), and its own pacer.
fn early_pace(
    window: &RegenWindow,
    gate: &AtomicBool,
    paced: &AtomicBool,
    (cap, open): (u64, u64),
) -> EarlyPace {
    let mut report = EarlyPace::default();
    loop {
        if gate.load(Ordering::Acquire) {
            window.set_ahead(open);
            return report;
        }
        if window.is_closed() {
            return report;
        }
        let reading = paced.load(Ordering::Acquire).then(resident).flatten();
        if let Some(ahead) = early_step(true, window.ahead(), reading, window.parked(), cap) {
            window.set_ahead(ahead);
            report.readings += 1;
            report.most = report.most.max(ahead);
        }
        std::thread::sleep(PACE);
    }
}

/// What [`EarlyStart`] started: the streamed chunks' regenerator over the
/// class's final drops (with each dropped rank's chunk, for phase B to check
/// against the layout), and how long it waited for their fates.
#[derive(Default)]
pub(crate) struct EarlyRuns {
    pub(crate) live: Option<LiveRun>,
    /// When `live` started: every streamed chunk's fate was known.
    pub(crate) live_started: Option<Instant>,
    pub(crate) keys: Vec<(u64, StreamKey)>,
    pub(crate) streamed_waited: f64,
    pub(crate) error: Option<String>,
}

/// The arguments [`LiveRun::spawn`] takes besides its window, producer and
/// dropped chunks.
pub(crate) struct LiveArgs {
    pub(crate) elf_bytes: Vec<u8>,
    pub(crate) private_input: Vec<u8>,
    pub(crate) max_rows: crate::tables::MaxRowsConfig,
    pub(crate) window_cycles: usize,
    pub(crate) form: TraceForm,
    pub(crate) faults: LiveFaults,
    pub(crate) policy: AheadPolicy,
}

/// The streamed chunks' regenerator started before phase B, on a thread of
/// its own outside phase A's, once every streamed chunk's
/// fate is known (their groups commit first; each waited for through
/// [`stark::multilinear_block::BlockRegen::await_rank`], which answers nothing
/// for a table the arm may still drop). The thread is there from the walk's
/// end, before regeneration arms: it then waits for the arm's
/// drop-back, or for phase A's end, where every undropped table is kept and it
/// starts nothing. The rest's regenerator starts with phase B, from phase A's
/// final drops. Dropped before phase B takes it (the prove failed), it closes
/// the streamed window, so nothing waits on it, and joins.
pub(crate) struct EarlyStart {
    thread: Option<std::thread::JoinHandle<EarlyRuns>>,
    window: Option<Arc<RegenWindow>>,
    started: Instant,
    /// The early pacer: the window at its frontier until the finish has
    /// ended, then sized by the host's room until phase B opens `gate`
    /// ([`early_pace`]).
    pacer: Option<std::thread::JoinHandle<EarlyPace>>,
}

impl EarlyStart {
    /// `paced` is set once the finish has ended: until then the window holds
    /// only its frontier. `gate` opens when phase B starts.
    pub(crate) fn spawn(
        feed: stark::multilinear_block::BlockRegen,
        recorder: Arc<Recorder>,
        live: LiveArgs,
        gate: Arc<AtomicBool>,
        paced: Arc<AtomicBool>,
    ) -> Self {
        let started = Instant::now();
        let window = feed.windows().first().cloned();
        // Before phase B the window holds only what the host's room allows:
        // nothing ahead of its frontier while the finish runs and until the
        // early pacer's first reading after it, at most its phase-B size after.
        let cap = match live.policy {
            AheadPolicy::Fixed(bytes) => bytes,
            AheadPolicy::Adaptive => AHEAD_CAP,
        };
        let open = live.policy.initial();
        let pacer = window.as_ref().and_then(|window| {
            window.set_ahead(0);
            let (window, gate) = (Arc::clone(window), Arc::clone(&gate));
            std::thread::Builder::new()
                .name("regen-early-pacer".to_string())
                .spawn(move || early_pace(&window, &gate, &paced, (cap, open)))
                .ok()
        });
        let window_in = window.clone();
        let thread = std::thread::Builder::new()
            .name("regen-early".to_string())
            .spawn(move || {
                let mut runs = EarlyRuns::default();
                let Some(window) = window_in else {
                    return runs;
                };
                // Every streamed chunk's fate: phase A placed them all before
                // the rest, and their groups commit first.
                let base = loop {
                    if let Some(base) = recorder.rest_base() {
                        break base;
                    }
                    if window.is_closed() {
                        runs.error = Some("the streamed chunks were never all placed".to_string());
                        return runs;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                };
                let mut keyed = Vec::new();
                for t in 0..base {
                    let Some(key) = recorder.chunk_at(t) else {
                        continue;
                    };
                    let (decision, waited) = feed.await_rank(0, t as u64);
                    runs.streamed_waited += waited.as_secs_f64();
                    match decision {
                        stark::multilinear_block::RankDecision::Dropped(slot) => {
                            keyed.push((key, slot));
                            runs.keys.push((t as u64, key));
                        }
                        stark::multilinear_block::RankDecision::Kept => {}
                        stark::multilinear_block::RankDecision::Stopped => {
                            runs.error = Some(format!(
                                "the prove ended before streamed chunk {t}'s fate was known"
                            ));
                            return runs;
                        }
                    }
                }
                if !keyed.is_empty() {
                    match feed.take_producer(0) {
                        Some(producer) => {
                            runs.live_started = Some(Instant::now());
                            runs.live = Some(LiveRun::spawn(
                                live.elf_bytes,
                                live.private_input,
                                live.max_rows,
                                live.window_cycles,
                                window,
                                producer,
                                keyed,
                                live.form,
                                live.faults,
                                live.policy,
                                Some(gate),
                            ));
                        }
                        None => {
                            runs.error =
                                Some("the streamed chunks' window has no producer".to_string());
                        }
                    }
                }
                runs
            });
        Self {
            // No thread: the closure, its runs and the producer it would have
            // taken went with it; phase B finds no producer and refuses.
            thread: thread.ok(),
            window,
            started,
            pacer,
        }
    }

    /// When its thread was spawned (its regenerator starts later, once the
    /// fates are known: [`EarlyRuns::live_started`]).
    pub(crate) fn started(&self) -> Instant {
        self.started
    }

    /// The runs it started, once it has (phase B's start: every streamed
    /// chunk's fate is known by phase A's end), and the early pacer, which
    /// ends once phase B opens the gate.
    pub(crate) fn join(mut self) -> (EarlyRuns, Option<std::thread::JoinHandle<EarlyPace>>) {
        let pacer = self.pacer.take();
        let runs = match self.thread.take() {
            Some(thread) => thread.join().unwrap_or_else(|_| EarlyRuns {
                error: Some("the early regeneration thread panicked".to_string()),
                ..EarlyRuns::default()
            }),
            None => EarlyRuns {
                error: Some("the early regeneration thread did not start".to_string()),
                ..EarlyRuns::default()
            },
        };
        (runs, pacer)
    }
}

impl Drop for EarlyStart {
    fn drop(&mut self) {
        if let Some(window) = &self.window
            && (self.thread.is_some() || self.pacer.is_some())
        {
            window.close("the block's prove ended before phase B");
        }
        // Its run closes the window and joins as it drops; the early pacer
        // ends once the window is closed.
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(pacer) = self.pacer.take() {
            let _ = pacer.join();
        }
    }
}

/// The `BLOCK REGEN dropped` line: what phase A dropped, of `recipes` streamed
/// chunks (always with no disk: the line reads as it did beside a store).
pub(crate) fn dropped_line(
    mode: RegenMode,
    report: &stark::multilinear_block::DropReport,
    recipes: usize,
) -> String {
    let armed = match report.armed {
        Some(at) => format!("armed at {at:.1} s"),
        None if mode == RegenMode::Always => "always".to_string(),
        None => "never armed".to_string(),
    };
    format!(
        "BLOCK REGEN dropped: {mode:?} (no disk) · {} chunks {:.2} GiB (drop-back {} chunks {:.2} GiB) · \
         {armed} · {recipes} recipes · {} refused (no longer on the host) · {} held (their group \
         dropped another class) · {} dropped as their records, {:.2} GiB of records",
        report.tables,
        report.bytes as f64 / GIB,
        report.back_tables,
        report.back_bytes as f64 / GIB,
        report.refused_late,
        report.held,
        report.records.0,
        report.records.1 as f64 / GIB,
    )
}

/// The `BLOCK REGEN keep` line under partial drops: the keep budget
/// ([`stark::multilinear_block::BlockRegen::keep_cells`]) and the arming point
/// it is read against (the main cells committed, the candidates kept by then),
/// and what the budget dropped back.
pub(crate) fn keep_line(report: &stark::multilinear_block::DropReport) -> String {
    let g = |cells: u64| cells as f64 / 1e9;
    let absolute = report
        .keep_cells
        .map(|cells| format!("{:.2} G cells (LAMBDA_VM_BLOCK_KEEP_CELLS_G)", g(cells)));
    let below = report.keep_below.map(|cells| {
        format!(
            "{:.2} G cells below arming (LAMBDA_VM_BLOCK_KEEP_BACK_G)",
            g(cells)
        )
    });
    let budget = match (absolute, below) {
        (Some(a), Some(b)) => format!("budget {a} or {b}, the lower"),
        (Some(one), None) | (None, Some(one)) => format!("budget {one}"),
        (None, None) => "budget off".to_string(),
    };
    let Some(at) = report.armed else {
        return format!("BLOCK REGEN keep: {budget} · never armed");
    };
    let cells = report
        .armed_cells
        .map_or_else(|| "-".to_string(), |cells| format!("{:.2}", g(cells)));
    let used = report.budget.map_or_else(String::new, |cells| {
        format!(" · the budget used {:.2} G cells", g(cells))
    });
    format!(
        "BLOCK REGEN keep: {budget} · armed at {at:.1} s with {cells} G cells committed and {} \
         candidates kept, {:.2} GiB · dropped back by the budget {} chunks {:.2} GiB{used}",
        report.armed_kept.0,
        report.armed_kept.1 as f64 / GIB,
        report.keep_back.0,
        report.keep_back.1 as f64 / GIB,
    )
}

/// The shadow's readout once phase B is done: the `BLOCK REGEN` lines (what
/// phase A recorded against the `streamed` chunks of `streamed_cells` cells,
/// what the shadow did and each mismatch and failure, the first 20; the plan
/// in group order and rest first over phase B's group `spans`; when the shadow
/// was joined) and the counts. `group_of` gives a streamed chunk's group;
/// phase B took `prove` seconds from `prove_offset` seconds after the
/// regenerator started, and its join waited `joined` seconds after phase B.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shadow_readout(
    recipes: &[Recipe],
    stray: usize,
    report: &ShadowReport,
    group_of: &dyn Fn(StreamTable, usize) -> Option<usize>,
    streamed: usize,
    streamed_cells: u64,
    spans: &[(f64, f64)],
    prove: f64,
    prove_offset: f64,
    joined: f64,
) -> RegenStamps {
    let mut lines = vec![
        recorded_line(recipes, stray, streamed, streamed_cells),
        report.line(),
    ];
    lines.extend(
        report
            .mismatches
            .iter()
            .take(20)
            .map(|m| format!("BLOCK REGEN MISMATCH {m}")),
    );
    lines.extend(
        report
            .failures
            .iter()
            .take(20)
            .map(|f| format!("BLOCK REGEN FAILED {f}")),
    );
    let of = |r: &Recipe| group_of(r.table, r.index);
    let mut would_wait_rest_first = None;
    for order in [PlanOrder::GroupOrder, PlanOrder::RestFirst] {
        let p = plan(recipes, &of, report, spans, prove_offset, order);
        if order == PlanOrder::RestFirst && p.missing == 0 && p.ungrouped == 0 {
            would_wait_rest_first = Some(p.would_wait);
        }
        lines.push(p.line(order, report, prove, prove_offset));
    }
    lines.push(format!(
        "BLOCK REGEN shadow joined {joined:.2} s after phase B"
    ));
    RegenStamps {
        recipes: recipes.len(),
        digested: recipes.iter().filter(|r| r.packed.is_some()).count(),
        stray,
        regenerated: report.regenerated.len(),
        mismatches: report.mismatches.len(),
        failed: report.failures.len(),
        missing: report.missing(),
        error: report.error.clone(),
        would_wait_rest_first,
        lines,
        ..RegenStamps::default()
    }
}

/// What a shadow run left for the readout ([`super::BlockStamps::regen`]).
#[derive(Clone, Debug, Default)]
pub struct RegenStamps {
    pub recipes: usize,
    /// Live regeneration: the chunks phase A dropped, and their packed bytes.
    pub dropped: usize,
    pub dropped_bytes: u64,
    /// The chunks parked as droppable when live regeneration armed, before
    /// any drop-back: what a hand-off at that moment could drop.
    pub armed_kept: usize,
    pub digested: usize,
    pub stray: usize,
    pub regenerated: usize,
    pub mismatches: usize,
    pub failed: usize,
    pub missing: usize,
    pub error: Option<String>,
    /// Would-wait under the rest-first plan, when it is known.
    pub would_wait_rest_first: Option<f64>,
    /// Of `dropped` and `regenerated`, the rest's tables (N3: KECCAK_RND's and
    /// LT's, built again from the kept lists).
    pub rest_dropped: usize,
    pub rest_regenerated: usize,
    /// Tables phase B could rebuild kept on the host because their group
    /// dropped the other class (N3's one class a group).
    pub held: usize,
    /// The groups in the order phase B took them.
    pub phase_b_order: Vec<usize>,
    /// Seconds before phase B the regenerators started (N4c), when they
    /// started at the finish's end.
    pub head_start: Option<f64>,
    /// The `BLOCK REGEN` lines.
    pub lines: Vec<String>,
}

/// The `BLOCK REGEN phase B order taken` line (N3): the order phase B took,
/// run-length by each group's rebuilt class (`P` nothing rebuilt, `S` the
/// streamed chunks, `R` the rest), and the rest's share of the rebuilt groups'
/// `cells` started by each tenth of phase B (`spans`: each group's start and
/// end, seconds), against its share of them all, the plan's.
pub(crate) fn order_taken_line(
    order: &[usize],
    classes: &[Option<usize>],
    cells: &[u64],
    spans: &[(f64, f64)],
) -> String {
    let class = |g: usize| classes.get(g).copied().flatten();
    let mut runs: Vec<(char, usize)> = Vec::new();
    for &g in order {
        let c = match class(g) {
            None => 'P',
            Some(0) => 'S',
            Some(_) => 'R',
        };
        match runs.last_mut() {
            Some((last, n)) if *last == c => *n += 1,
            _ => runs.push((c, 1)),
        }
    }
    let cells_of = |g: usize| cells.get(g).copied().unwrap_or(0) as f64;
    let (mut rest_all, mut rebuilt_all) = (0.0, 0.0);
    for &g in order {
        if let Some(c) = class(g) {
            rebuilt_all += cells_of(g);
            if c > 0 {
                rest_all += cells_of(g);
            }
        }
    }
    let share = |rest: f64, all: f64| {
        if all > 0.0 {
            format!("{:.2}", rest / all)
        } else {
            "-".to_string()
        }
    };
    let begin = spans.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let end = spans.iter().map(|s| s.1).fold(f64::NEG_INFINITY, f64::max);
    let tenths: Vec<String> = (1..=10)
        .map(|k| {
            let by = begin + (end - begin) * k as f64 / 10.0;
            let (mut rest, mut all) = (0.0, 0.0);
            for &g in order {
                if class(g).is_some() && spans.get(g).is_some_and(|s| s.0 <= by) {
                    all += cells_of(g);
                    if class(g) > Some(0) {
                        rest += cells_of(g);
                    }
                }
            }
            share(rest, all)
        })
        .collect();
    format!(
        "BLOCK REGEN phase B order taken: rest share of the rebuilt cells started by each tenth \
         of phase B [{}] against {} overall · {}",
        tenths.join(", "),
        share(rest_all, rebuilt_all),
        runs.iter()
            .map(|(c, n)| format!("{c}{n}"))
            .collect::<Vec<_>>()
            .join(" ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The keep line says the budget, the arming point (time, G cells, the
    /// candidates kept) and what the budget dropped back; a run that never
    /// armed says so.
    #[test]
    fn the_keep_line_says_the_budget_and_the_arming_point() {
        let report = stark::multilinear_block::DropReport {
            armed: Some(16.04),
            armed_cells: Some(20_724_000_000),
            armed_kept: (477, 41 << 30),
            keep_cells: Some(20_900_000_000),
            keep_back: (3, 1 << 29),
            ..Default::default()
        };
        assert_eq!(
            keep_line(&report),
            "BLOCK REGEN keep: budget 20.90 G cells (LAMBDA_VM_BLOCK_KEEP_CELLS_G) · armed at 16.0 s \
             with 20.72 G cells committed and 477 candidates kept, 41.00 GiB · dropped back by the \
             budget 3 chunks 0.50 GiB"
        );
        let off = stark::multilinear_block::DropReport::default();
        assert_eq!(
            keep_line(&off),
            "BLOCK REGEN keep: budget off · never armed"
        );
        // Relative to the arming point: the margin, and the budget it used.
        let relative = stark::multilinear_block::DropReport {
            armed: Some(15.0),
            armed_cells: Some(21_100_000_000),
            armed_kept: (488, 40 << 30),
            keep_below: Some(1_300_000_000),
            budget: Some(19_800_000_000),
            keep_back: (31, 5 << 29),
            ..Default::default()
        };
        assert_eq!(
            keep_line(&relative),
            "BLOCK REGEN keep: budget 1.30 G cells below arming (LAMBDA_VM_BLOCK_KEEP_BACK_G) · armed \
             at 15.0 s with 21.10 G cells committed and 488 candidates kept, 40.00 GiB · dropped back by \
             the budget 31 chunks 2.50 GiB · the budget used 19.80 G cells"
        );
        let both = stark::multilinear_block::DropReport {
            keep_cells: Some(20_900_000_000),
            keep_below: Some(1_300_000_000),
            ..Default::default()
        };
        assert_eq!(
            keep_line(&both),
            "BLOCK REGEN keep: budget 20.90 G cells (LAMBDA_VM_BLOCK_KEEP_CELLS_G) or 1.30 G cells \
             below arming (LAMBDA_VM_BLOCK_KEEP_BACK_G), the lower · never armed"
        );
    }

    /// The order line (N3): the classes in the order taken, run-length, and
    /// the rest's share of the rebuilt cells started by each tenth of phase B.
    #[test]
    fn the_order_line_reads_the_rest_share_over_phase_b() {
        // Groups 0 and 1 streamed, 2 and 3 rest, 4 plain; phase B takes the
        // plain one, then S R S R, each a second long.
        let classes = [Some(0), Some(0), Some(1), Some(1), None];
        let cells = [10, 10, 30, 30, 5];
        let order = [4, 0, 2, 1, 3];
        let mut spans = [(0.0, 0.0); 5];
        for (p, &g) in order.iter().enumerate() {
            spans[g] = (p as f64, p as f64 + 1.0);
        }
        assert_eq!(
            order_taken_line(&order, &classes, &cells, &spans),
            "BLOCK REGEN phase B order taken: rest share of the rebuilt cells started by each tenth \
             of phase B [-, 0.00, 0.00, 0.75, 0.75, 0.60, 0.60, 0.75, 0.75, 0.75] against 0.75 overall \
             · P1 S1 R1 S1 R1"
        );
        assert!(
            order_taken_line(&[0, 1], &[None, None], &[1, 1], &[(0.0, 1.0), (1.0, 2.0)])
                .ends_with("[-, -, -, -, -, -, -, -, -, -] against - overall · P2")
        );
    }

    /// ★ The production default: unset → `auto`; a set regen is read when
    /// the prove starts.
    #[test]
    fn the_production_regen_is_auto_unless_its_knob_is_set() {
        assert_eq!(production_regen_from(None), Some(RegenMode::Auto));
        for regen in ["off", "shadow", "auto", "always", "bogus"] {
            assert_eq!(production_regen_from(Some(regen)), None, "{regen}");
        }
        // A set regen parses as it did; unset, alone, it is off.
        assert_eq!(parse_regen_mode(None).unwrap(), RegenMode::Off);
        assert!(parse_regen_mode(Some("bogus")).is_err());
        assert_eq!(
            regen_mode_line(RegenMode::Auto, true, false, None),
            "BLOCK REGEN mode: Auto · LAMBDA_VM_BLOCK_REGEN unset · no disk"
        );
        assert_eq!(
            regen_mode_line(RegenMode::Auto, true, true, None),
            format!(
                "BLOCK REGEN mode: Auto · LAMBDA_VM_BLOCK_REGEN unset · every table held: \
                 {REGEN_OFF_UNDER_SLOTS}"
            )
        );
        assert_eq!(
            regen_mode_line(RegenMode::Off, false, false, Some(" off ")),
            "BLOCK REGEN mode: Off · LAMBDA_VM_BLOCK_REGEN=off"
        );
    }

    /// The head-start line, with a start and without.
    #[test]
    fn the_early_start_says_its_head_start() {
        let pace = EarlyPace {
            readings: 14,
            most: 2 << 30,
        };
        assert_eq!(
            head_start_line(Some(3.4), Some(9.75), Some(0.02), Some(pace)),
            "BLOCK REGEN head start: 3.40 s before phase B (the streamed chunks' regenerator \
             started when their fates were known, its thread 9.75 s before phase B; the rest's \
             with phase B) · streamed chunks' fates awaited 0.02 s · its window sized by the \
             host's room until phase B: most 2.00 GiB, 14 readings"
        );
        assert_eq!(
            head_start_line(None, Some(9.75), None, None),
            "BLOCK REGEN head start: none (the regenerators started with phase B)"
        );
        // Before phase B the window holds only the room under the peak less
        // the margin, capped at its phase-B size.
        const G: u64 = 1 << 30;
        assert_eq!(early_ahead(70 * G, 60 * G, 0, 16 * G), 6 * G, "70 − 60 − 4");
        assert_eq!(early_ahead(70 * G, 66 * G, 0, 16 * G), 0, "no room");
        assert_eq!(
            early_ahead(70 * G, 69 * G, 3 * G, 16 * G),
            0,
            "room 0 with 3 parked"
        );
        assert_eq!(early_ahead(100 * G, 50 * G, 0, 16 * G), 16 * G, "capped");
    }

    /// `LAMBDA_VM_BLOCK_REGEN_GENERATORS`: a count from 1 to 16, else the
    /// streamed regenerator's default, 3; a word that is not a number refuses.
    #[test]
    fn the_generators_read_their_knob() {
        assert_eq!(REGEN_GENERATORS, 3);
        assert_eq!(parse_generators(None), REGEN_GENERATORS);
        assert_eq!(parse_generators(Some("1")), 1);
        assert_eq!(parse_generators(Some(" 3 ")), 3);
        assert_eq!(parse_generators(Some("16")), 16);
        for bad in ["", "0", "17"] {
            assert_eq!(parse_generators(Some(bad)), REGEN_GENERATORS, "{bad:?}");
        }
        for junk in ["-1", "many"] {
            let refused = std::panic::catch_unwind(|| parse_generators(Some(junk)));
            assert!(refused.is_err(), "{junk:?} refuses the run");
        }
    }

    /// `LAMBDA_VM_BLOCK_REGEN_REST_GENERATORS`: a count from 1 to 16 for the
    /// rest's regenerator alone; unset or unreadable, the count
    /// `LAMBDA_VM_BLOCK_REGEN_GENERATORS` sets; neither, the default, 4.
    #[test]
    fn the_rest_generators_read_their_knob_then_the_shared_one() {
        assert_eq!(REGEN_REST_GENERATORS, 4);
        assert_eq!(parse_rest_generators(None, None), REGEN_REST_GENERATORS);
        for bad in ["", "0", "17"] {
            assert_eq!(
                parse_rest_generators(Some(bad), None),
                REGEN_REST_GENERATORS,
                "{bad:?}"
            );
            assert_eq!(
                parse_rest_generators(None, Some(bad)),
                REGEN_REST_GENERATORS,
                "{bad:?}"
            );
            assert_eq!(parse_rest_generators(Some(bad), Some("6")), 6, "{bad:?}");
        }
        assert_eq!(
            parse_rest_generators(None, Some("6")),
            6,
            "the shared knob alone sets both"
        );
        assert_eq!(parse_rest_generators(Some("5"), Some("3")), 5);
        assert_eq!(parse_rest_generators(Some(" 16 "), None), 16);
    }

    /// While the finish runs the early window keeps its frontier whatever the
    /// host's room (the regenerator must not rebuild beside the finish); after
    /// it, it takes the room in whole steps; with no reading it sets nothing.
    #[test]
    fn the_early_window_keeps_its_frontier_until_the_finish_ends() {
        const G: u64 = 1 << 30;
        let room = Some((100 * G, 50 * G));
        assert_eq!(
            early_step(false, 0, room, 0, 16 * G),
            None,
            "the finish runs"
        );
        assert_eq!(early_step(false, 3 * G, room, 0, 16 * G), None);
        assert_eq!(
            early_step(true, 0, room, 0, 16 * G),
            Some(16 * G),
            "after it"
        );
        assert_eq!(
            early_step(true, 0, Some((70 * G, 60 * G)), 0, 16 * G),
            Some(6 * G)
        );
        assert_eq!(
            early_step(true, 0, Some((70 * G, 66 * G)), 0, 16 * G),
            Some(0),
            "no room"
        );
        assert_eq!(early_step(true, 0, None, 0, 16 * G), None, "no reading");
        // The pacer itself: its frontier while `paced` is unset, and phase B's
        // size once the gate opens.
        let (window, _producer) = RegenWindow::new(4 * G);
        window.set_ahead(0);
        let (gate, paced) = (AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            let pacer = s.spawn(|| early_pace(&window, &gate, &paced, (16 * G, 4 * G)));
            std::thread::sleep(PACE * 2);
            assert_eq!(window.ahead(), 0, "the frontier while the finish runs");
            gate.store(true, Ordering::Release);
            let report = pacer.join().expect("the pacer");
            assert_eq!((report.readings, report.most), (0, 0));
        });
        assert_eq!(window.ahead(), 4 * G, "phase B's size at the gate");
    }

    /// `LAMBDA_VM_BLOCK_REGEN`: `off` (and unset), `shadow`, `auto`, `always`;
    /// anything else is refused (an error, not a panic).
    #[test]
    fn the_regen_mode_reads_its_knob() {
        assert_eq!(parse_regen_mode(None).unwrap(), RegenMode::Off);
        assert_eq!(parse_regen_mode(Some(" off ")).unwrap(), RegenMode::Off);
        assert_eq!(parse_regen_mode(Some("shadow")).unwrap(), RegenMode::Shadow);
        assert_eq!(parse_regen_mode(Some("auto")).unwrap(), RegenMode::Auto);
        assert_eq!(parse_regen_mode(Some("always")).unwrap(), RegenMode::Always);
        for bad in ["", "on", "Shadow", "1", "Auto", "ALWAYS"] {
            assert!(parse_regen_mode(Some(bad)).is_err(), "{bad:?}");
        }
        assert!(!RegenMode::Off.live() && !RegenMode::Shadow.live());
        assert!(RegenMode::Auto.live() && RegenMode::Always.live());
    }

    /// ★ The adaptive window: what the peak leaves above the resident set (the
    /// window's own deposits left out), less 4 GiB, in [4, 16] GiB.
    #[test]
    fn the_adaptive_window_is_clamped_to_its_bounds() {
        const G: u64 = 1 << 30;
        // Phase B at T200 (RYZEN 049): a 72.5 GiB peak over ≈ 15 GiB: the cap.
        assert_eq!(adaptive_ahead(72 * G + G / 2, 15 * G, 0), AHEAD_CAP);
        // p90 with no disk (RYZEN 044): a 66 GiB peak over ≈ 56: in between.
        assert_eq!(adaptive_ahead(66 * G, 56 * G, 0), 6 * G);
        // The window's own deposits are left out: the same window.
        assert_eq!(adaptive_ahead(66 * G, 59 * G, 3 * G), 6 * G);
        // No room above the resident set, or above the peak: the floor.
        assert_eq!(adaptive_ahead(60 * G, 58 * G, 0), AHEAD_FLOOR);
        assert_eq!(adaptive_ahead(60 * G, 61 * G, 0), AHEAD_FLOOR);
        assert_eq!(adaptive_ahead(0, 0, 0), AHEAD_FLOOR);
        // Exactly at either bound.
        assert_eq!(adaptive_ahead(30 * G, 22 * G, 0), AHEAD_FLOOR);
        assert_eq!(adaptive_ahead(30 * G, 10 * G, 0), AHEAD_CAP);
        assert_eq!(adaptive_ahead(u64::MAX, 0, u64::MAX), AHEAD_CAP);
    }

    /// Above the floor, the window and the resident set without it never
    /// pass the peak less the margin: the window holds only memory the run has
    /// already reached.
    #[test]
    fn the_adaptive_window_never_passes_the_peak() {
        const G: u64 = 1 << 30;
        for hwm in (0..=120).step_by(3).map(|g| g * G) {
            for rss in (0..=120).step_by(5).map(|g| g * G) {
                for parked in [0, G, 3 * G, 16 * G] {
                    let ahead = adaptive_ahead(hwm, rss, parked);
                    assert!((AHEAD_FLOOR..=AHEAD_CAP).contains(&ahead));
                    if ahead > AHEAD_FLOOR {
                        let base = rss.saturating_sub(parked);
                        assert!(base + ahead + AHEAD_MARGIN <= hwm, "{hwm} {rss} {parked}");
                    }
                }
            }
        }
    }

    /// The pacer moves the window in whole steps, and only once the reading is
    /// a step away: a reading that churns inside a step (a chunk taken or
    /// deposited) moves nothing, even across a whole GiB; a drift moves it a
    /// step at a time; the window never stands a step or more above the reading.
    #[test]
    fn the_pacer_steps_past_the_window_churn() {
        const G: u64 = 1 << 30;
        assert_eq!(paced_ahead(4 * G, 16 * G), 16 * G);
        assert_eq!(paced_ahead(16 * G, 4 * G), 4 * G);
        assert_eq!(paced_ahead(6 * G, 6 * G + G / 2), 6 * G, "inside a step up");
        assert_eq!(
            paced_ahead(6 * G, 6 * G - G / 2),
            6 * G,
            "inside a step down"
        );
        assert_eq!(paced_ahead(6 * G, 5 * G), 5 * G, "a step down");
        assert_eq!(paced_ahead(6 * G, 7 * G + G / 3), 7 * G, "a step up, whole");
        // Churn of ± 0.3 GiB around 6.5 and around 6.0 GiB (across a whole
        // GiB): one or two moves up from 4 GiB, then none.
        for centre in [6 * G + G / 2, 6 * G] {
            let mut now = 4 * G;
            let mut moves = 0;
            for k in 0..400u64 {
                let reading = centre + (k % 7) * G / 10 - 3 * G / 10;
                let next = paced_ahead(now, reading);
                moves += usize::from(next != now);
                now = next;
                assert!(now < reading + PACE_STEP, "{now} over {reading}");
            }
            assert!((1..=2).contains(&moves), "{moves} moves around {centre}");
        }
        // A drift from 16 to 4 GiB in steps of 0.1 GiB: twelve moves down.
        let (mut now, mut shrank) = (16 * G, 0);
        for k in 0..=120u64 {
            let reading = (16 * G).saturating_sub(k * G / 10).max(4 * G);
            let next = paced_ahead(now, reading);
            shrank += usize::from(next < now);
            assert!(next <= now);
            now = next;
            assert!(now < reading + PACE_STEP);
        }
        assert_eq!((now, shrank), (4 * G, 12));
    }

    /// `LAMBDA_VM_BLOCK_REGEN_AHEAD_GIB` fixes the window (RYZEN 052's arms);
    /// unset or unreadable, it is adaptive, from the floor.
    #[test]
    fn the_window_knob_overrides_the_adaptive_window() {
        const G: u64 = 1 << 30;
        assert_eq!(ahead_policy_from(Some("04")), AheadPolicy::Fixed(4 * G));
        assert_eq!(ahead_policy_from(Some(" 32 ")), AheadPolicy::Fixed(32 * G));
        assert_eq!(ahead_policy_from(Some("0.5")), AheadPolicy::Fixed(G / 2));
        assert_eq!(ahead_policy_from(None), AheadPolicy::Adaptive);
        for bad in ["", "x", "-1", "nan", "inf"] {
            assert_eq!(
                ahead_policy_from(Some(bad)),
                AheadPolicy::Adaptive,
                "{bad:?}"
            );
        }
        assert_eq!(AheadPolicy::Fixed(16 * G).initial(), 16 * G);
        assert_eq!(AheadPolicy::Adaptive.initial(), AHEAD_FLOOR);
        assert!(pacer_line(AheadPolicy::Fixed(16 * G), None).contains("fixed 16.00 GiB"));
        let r = PacerReport {
            first: Some(4 * G),
            most: 16 * G,
            last: 16 * G,
            readings: 9,
            grew: 3,
            shrank: 1,
        };
        let line = pacer_line(AheadPolicy::Adaptive, Some(&r));
        assert!(
            line.contains(
                "first 4.00 GiB · most 16.00 GiB · last 16.00 GiB · 9 readings · grew 3 times · \
                 shrank 1 times"
            ),
            "{line}"
        );
    }

    /// A chunk's first op in the windows: lists of 3, 3, 9 and 14 ops after
    /// windows 0..4 (window 1 added none), chunks of 4 ops.
    #[test]
    fn a_chunks_first_op_is_found_in_its_window() {
        let ends = [3, 3, 9, 14];
        assert_eq!(first_window(&ends, 0), Some((0, 0)));
        assert_eq!(first_window(&ends, 4), Some((2, 1)));
        assert_eq!(first_window(&ends, 8), Some((2, 5)));
        assert_eq!(first_window(&ends, 12), Some((3, 3)));
        assert_eq!(first_window(&ends, 14), None);
        assert_eq!(first_window(&[], 0), None);
    }

    fn recipe(table: StreamTable, index: usize, order: usize) -> Recipe {
        Recipe {
            table,
            index,
            ops: 4,
            first: Some((order, 0)),
            last_window: order,
            order,
            packed: Some(Packed {
                digest: [0, 0],
                rows: 10,
                cols: 10,
                bytes: 100,
            }),
        }
    }

    fn ready(table: StreamTable, index: usize, at: f64, matched: bool) -> Regenerated {
        Regenerated {
            table,
            index,
            ready: at,
            matched,
            bytes: 100,
        }
    }

    /// ★ The plan over five groups of phase B, each 2 s: groups 0 and 1 hold
    /// the streamed chunks (CPU[0], LT[0] in 0; CPU[1] in 1), groups 2–4 the
    /// rest. In group order group 0 is needed at once and group 1 when group 0
    /// starts (0 s); rest first, the groups run 2 3 4 0 1, so group 0 is needed
    /// when group 4 starts (4 s) and group 1 when group 0 starts (6 s).
    /// Lateness is ready − need on phase B's clock; the would-wait the largest,
    /// at least 0; a mismatched chunk is missing, and the line says n/a.
    #[test]
    fn the_plan_reads_phase_b_in_group_order_and_rest_first() {
        use StreamTable::{Cpu, Lt};
        let recipes = [recipe(Cpu, 0, 0), recipe(Lt, 0, 1), recipe(Cpu, 1, 2)];
        let group_of = |r: &Recipe| Some(usize::from(r.table == Cpu && r.index == 1));
        let groups: Vec<(f64, f64)> = (0..5)
            .map(|g| (2.0 * g as f64, 2.0 * g as f64 + 2.0))
            .collect();
        let mut report = ShadowReport::new(3, 0, 2);
        report.regenerated = vec![
            ready(Cpu, 0, 3.0, true),
            ready(Lt, 0, 5.0, true),
            ready(Cpu, 1, 8.0, true),
        ];
        let p = plan(
            &recipes,
            &group_of,
            &report,
            &groups,
            0.0,
            PlanOrder::GroupOrder,
        );
        assert_eq!((p.planned, p.missing, p.ungrouped, p.late), (3, 0, 0, 3));
        assert_eq!((p.streamed_groups, p.other_groups), (2, 3));
        assert_eq!(p.worst, Some((Cpu, 1, 8.0)));
        assert!((p.would_wait - 8.0).abs() < 1e-9);
        let p = plan(
            &recipes,
            &group_of,
            &report,
            &groups,
            0.0,
            PlanOrder::RestFirst,
        );
        assert!((p.head - 4.0).abs() < 1e-9, "{p:?}");
        // CPU[0] 3 − 4, MEMW[0] 5 − 4, CPU[1] 8 − 6.
        assert_eq!(p.late, 2);
        assert_eq!(p.worst, Some((Cpu, 1, 2.0)));
        assert!((p.would_wait - 2.0).abs() < 1e-9);
        // The regenerator 3 s ahead of phase B: everything early.
        let p = plan(
            &recipes,
            &group_of,
            &report,
            &groups,
            3.0,
            PlanOrder::RestFirst,
        );
        assert_eq!((p.late, p.would_wait), (0, 0.0));
        // A mismatched chunk is missing, and the line says n/a.
        report.regenerated[1].matched = false;
        let p = plan(
            &recipes,
            &group_of,
            &report,
            &groups,
            0.0,
            PlanOrder::RestFirst,
        );
        assert_eq!(p.missing, 1);
        assert!(
            p.line(PlanOrder::RestFirst, &report, 10.0, 0.0)
                .contains("would-wait n/a")
        );
        // A chunk whose group is unknown is not planned against anything.
        let p = plan(
            &recipes,
            &|_| None,
            &report,
            &groups,
            0.0,
            PlanOrder::RestFirst,
        );
        assert_eq!(p.ungrouped, 3);
    }
}
