//! The block proved with the multilinear argument in ONE proof, no epochs:
//! prove-and-retire on WHIR.
//!
//! Same executor, traces and AIRs as [`crate::multilinear_prove`], at a table
//! height the card proves today (2^21 by default); every chunk of every table
//! type is a table of the proof — including KECCAK_RND, split at 2^16 rows so
//! no argument is taller than today's — and memory is the monolithic PAGE
//! argument (no local-to-global bookend, no cross-epoch proof).
//!
//! The proof is [`stark::multilinear_block`]'s: the tables split into groups a
//! card holds ([`multilinear_block::block_groups`], a function of the shapes and of
//! [`BlockFormat`]); phase A commits each group and lets its codewords go;
//! every root goes into the transcript and `(z, α, β)` are drawn once; phase B
//! argues and opens each group on its own fork of that transcript. The bus
//! balance is checked once, over every table of the block.
//!
//! The columns an in-guest verifier cannot evaluate — DECODE's, and the dense
//! genesis pages' — are settled by PREPARED openings ([`prepared_tables`]): one
//! stack a group, which both sides derive from the program and the partition,
//! absorbed after the groups' roots and opened on the group's fork, as an epoch
//! settles DECODE.
//!
//! ★ #1010's epoch pipeline is untouched: this is a separate entry point with a
//! statement tag of its own ([`statement::MULTILINEAR_BLOCK_TAG`]).

use crypto::fiat_shamir::is_transcript::IsTranscript;
use executor::elf::Elf;
use executor::vm::engine::{Engine, EngineKind};
use executor::vm::shadow::{ShadowCheck, WindowStart};
use math::field::element::FieldElement;
use multilinear::mle::Mle;
use multilinear::whir_chain::{ArgueFormat, ChainConfig, FinalPoly, GkrLadder, GroupFold};
use rayon::prelude::*;
use stark::multilinear_block::{self, BlockCommitted, GroupStamps};
use stark::multilinear_table::{
    BatchedArgue, CommittedTable, MultiProof, TableLayout, TableStatement,
    batched::{LocalArgue, VerifierChecks},
};
use stark::table::Table;
use stark::trace::TraceTable;
use std::borrow::Cow;
use std::time::Instant;

use crate::multilinear_prove::{
    absorb_tagged, chain_config_under, layout_of, preprocessed_mles, stacks,
    verifier_preprocessed_mles,
};
use crate::statement::{self, MULTILINEAR_BLOCK_TAG};
use crate::table_airs::{E, F};
use crate::tables::gpack::{self, TraceForm};
use crate::tables::local_bytes::{self, LocalCounts};
use crate::tables::trace_builder::{
    ChunkJob, CutPadding, FinishEarly, HostHoist, RowFamilies, StreamTable, Traces, WalkCuts,
    WindowStamps, WindowedTraceBuilder, exec_pad_probe, head_log, pad_write, parallel,
};
use crate::zf_format::ZfFormat;
use crate::{
    BlockAirInputs, Error, FIXED_TABLE_COUNT, MaxRowsConfig, ProofOptions, RuntimePageRange,
    TableCounts, VmAirs, block_airs,
};
use stark::proof::options::{BaseFormat, CapPolicy};

pub(crate) mod cluster;
#[cfg(all(test, feature = "test-security"))]
pub(crate) use cluster::range::{ECREC_TAMPER, EcrecTamper, SHA256_COUNT_OVER};
#[cfg(all(test, feature = "test-security"))]
pub(crate) use cluster::range::{LABEL_FAULT, LabelFault};
pub use cluster::tcp as cluster_tcp;
mod block_statement;
mod format;
mod memlog;
pub mod regen;
pub(crate) mod slot_plan;
mod verifier;
pub use block_statement::*;
pub use format::*;
pub use verifier::*;

/// Route-2 prototype (branch constant, never an env word): the prover cuts its groups by the slot
/// plan ([`slot_plan`]): KECCAK_RND's own full groups as today, CPU at 2^21 six a group, every other
/// table held to the finish and packed into slot tail groups and one page group.
///
/// Off under `blake2b-320` unless `route2-160` (the 160-bit PoC) is on: until route 2's fixed
/// program (its front sponge, descriptor and openings) is the 160-bit suite's, a 160-bit build keeps
/// its own grouping and labels and no statement is route 2's (governance rule 0 refuses the format
/// by name).
pub(crate) const ROUTE2_SLOT_GROUPS: bool =
    !cfg!(feature = "blake2b-320") || cfg!(feature = "route2-160");

/// Route 2's slot packing for one prove attempt, passed down the attempt's own call chain (never a
/// process-wide switch: two proves in one process, or the two machines of a pair, never see each
/// other's attempt). [`prove_block_whir_body`]'s group-cap retry is the only [`Self::Ordinary`]
/// attempt. The prover's choice only: the verifier derives labels and order from the statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotPacking {
    /// The slot plan (route 2's slot classes), which leaves the plan up front when it must pass
    /// [`BLOCK_MAX_GROUPS`] ([`Packer::slot_past_cap`]).
    Plan,
    /// The group-cap retry: a block whose slot plan passed [`BLOCK_MAX_GROUPS`] after all
    /// (SHA-256-heavy blocks: one SHA256 table a finish group) is proved again with the page and
    /// once-a-block tables in the slot plan's page group (its prepared roots the key's) and every
    /// other table in the ordinary cell packing from the start: the statement the up-front choice
    /// makes with no slot group sent. Such a statement is not route 2's (governance) and takes
    /// today's leaf. No proof byte of a block that fits the slot plan moves.
    Ordinary,
}

/// [`Deviations::skip_group_cap_choice`], false outside tests.
fn skip_group_cap_choice(_deviations: &Deviations) -> bool {
    #[cfg(test)]
    return _deviations.skip_group_cap_choice;
    #[cfg(not(test))]
    false
}

/// The packer's group-cap refusal, as its message words it ([`Packer::send`], `PackPlan::closed`).
const GROUP_CAP_REFUSAL: &str = "groups; this one reached";

/// The prover's own choices: none of them is in the proof.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct BlockOptions {
    pub max_rows: MaxRowsConfig,
    pub keccak_rnd_rows_log2: usize,
    /// ECDAS's tables are cut at 2^`ecdas_rows_log2` rows
    /// ([`BLOCK_ECDAS_ROWS_LOG2`] in production).
    pub ecdas_rows_log2: usize,
    /// KECCAK's tables are cut at 2^`keccak_rows_log2` rows
    /// ([`BLOCK_KECCAK_ROWS_LOG2`] in production).
    pub keccak_rows_log2: usize,
    /// COPY's tables are cut at 2^`copy_rows_log2` rows
    /// ([`BLOCK_COPY_ROWS_LOG2`] in production).
    pub copy_rows_log2: usize,
    /// The bottom levels each committed tree drops until its opening, on the
    /// card and on the host. Production: [`tree_drop_from_env`].
    pub drop_levels: multilinear::whir_commit::TreeDrop,
    /// `Some(k)`: build the traces in windows of 2^k cycles and commit each
    /// table as its chunk completes ([`WindowedTraceBuilder`]); `None`: build
    /// the whole run, then commit.
    pub window_log2: Option<usize>,
    /// With windows: the builder drops each streamed chunk's ops as the chunk
    /// leaves ([`WindowedTraceBuilder::drop_streamed_ops`]), so the build does
    /// not hold the run's op lists to its end; the traces are the same. On in
    /// production (D-MEMORY M1, FAST 501: 1× base −0.74 s, peak 47.4 → 36.6
    /// GiB, the 1.20× block proves).
    pub drop_streamed_ops: bool,
    /// With windows: `0` lays each streamed chunk out on the layout thread as
    /// it arrives; `n > 0` lays them out on `n` threads, packed in arrival
    /// order all the same (the same groups and proof bytes), while the layout
    /// thread lays out the rest of the run as soon as it is built. Production:
    /// [`BLOCK_LAYOUT_WORKERS`]. Once phase A uploads ahead, the inline layout
    /// closes the middle groups after the card is free; three workers close
    /// them in time (FAST 835: phase A −0.93 s, whole block −1.00 s, peak −0.68
    /// GiB at 1×). Unbounded they held more host memory as the block grew (BIG
    /// 390); `layout_ahead` bounds them (BIG 392: flat).
    pub layout_workers: usize,
    /// With `layout_workers > 0`: `Some(k)` lets at most `k + 1` streamed
    /// chunks be laid out (or in the making) and not yet packed, where the
    /// inline layout holds one; `None` leaves only the channels to bound them,
    /// which BIG 390 saw grow with the block. Production
    /// `Some(`[`BLOCK_LAYOUT_AHEAD`]`)`.
    pub layout_ahead: Option<usize>,
    /// How phase A holds each group's columns once committed
    /// ([`multilinear_block::Narrowing`]): production packs them narrow on the
    /// card, which leaves the proof's bytes as they are.
    pub narrow: multilinear_block::Narrowing,
    /// Phase A takes the next group and puts its columns on the card while the
    /// current group commits, when the ledger takes them
    /// ([`BlockCommitted::commit_groups`]); the commits and the proof's bytes
    /// are the same. Production: on.
    pub upload_ahead: bool,
    /// With windows: print where the host memory is, term by term, every half
    /// second and at each mark ([`memlog`]'s `BLOCK MEM` lines). A
    /// measurement; it moves no proof byte. Production reads
    /// `LAMBDA_VM_TRACE=memlog` (off by default).
    pub memlog: bool,
    /// With windows: the finish builds KECCAK_RND
    /// as its 2^`keccak_rnd_rows_log2`-row tables
    /// ([`WindowedTraceBuilder::keccak_rnd_chunks_at_finish`]) instead of one
    /// table that [`split_keccak_rnd`] then copies apart; the tables are the
    /// same. Production: on (BIG 561: the split's copy is the finish's last
    /// ≈ 6 GiB at 4.13×). A cut under 32 rows (tests) takes the split.
    pub finish_keccak_rnd_chunks: bool,
    /// With windows: the finish builds KECCAK and ECDAS as their
    /// 2^`keccak_rows_log2` / 2^`ecdas_rows_log2`-row
    /// tables ([`WindowedTraceBuilder::cuts_at_finish`]), each packed as it is
    /// built with [`Self::pack_finished`], instead of one wide table each that
    /// [`split_keccak`] and [`split_ecdas`] then copy apart;
    /// the tables are the same. Production: on (off, a test's A arm: built
    /// whole and wide, then split). At p90 the three are the rest's only wide tables (5.09 GiB) and
    /// the rest's layout transposes them into fresh pages (+4.7 GiB VmRSS, BIG
    /// 660).
    pub finish_cuts: bool,
    /// With windows, the pipelined layout and the finish's cuts: the finish
    /// streams the rest ([`WindowedTraceBuilder::finish_streamed`]): its tables
    /// built in waves in AIR order under a byte gate of
    /// [`Self::rest_layout_bytes`] (generated and not yet placed), each family's
    /// ops freed with its last table, the layout taking each table as it comes
    /// and the packer placing it, so the rest's first groups commit while the
    /// finish still builds the later ones. The tables, their order and the
    /// groups are the same. Production: on (off, a test's A arm and a build
    /// without `parallel`'s path: every table built at once, then laid out).
    pub finish_stream: bool,
    /// With windows: `Some(bytes)` lays the rest of the run out in AIR order,
    /// in waves of at most `bytes` of rows (a larger table is a wave of its
    /// own), each wave in parallel; `None` lays every table out at once. A
    /// table's column copy exists before its rows go, so laying out all of
    /// them at once holds most of the rest twice (BIG 561: ≈ 20 GiB at 4.13×,
    /// the block's high-water). The tables, their order and the groups are the
    /// same. Production: [`BLOCK_REST_LAYOUT_BYTES`].
    ///
    /// With the streamed finish ([`Self::finish_stream`]) the same bytes are
    /// its byte gate's budget, and the sliding finish has no waves: it starts
    /// each table as the gate admits it.
    pub rest_layout_bytes: Option<usize>,
    /// With the streamed finish sliding: at most this many estimated bytes of
    /// the rest's tables build at once, apart from the gate's budget
    /// ([`Self::rest_layout_bytes`]), which bounds what is held (built and not
    /// yet placed, or building). `None`: the budget alone. Production:
    /// [`BLOCK_REST_BUILD_BYTES`]. The tables, their order and the groups are
    /// the same.
    pub rest_build_bytes: Option<usize>,
    /// With windows: the finish packs each table it builds at the bytes its
    /// columns need as the table is generated
    /// ([`WindowedTraceBuilder::pack_finished_tables`]), and the table is laid
    /// out narrow from that, committed from the card and never held wide on
    /// the host. KECCAK, ECDAS and an unchunked KECCAK_RND stay wide.
    /// The proof's bytes are the same. Production: on.
    pub pack_finished: bool,
    /// G-pack (`tables::gpack`): the generators write each table packed as
    /// they generate it, with no 64-bit copy — every streamed chunk (laid out
    /// narrow from that, when the groups are held narrow) and, with
    /// [`Self::pack_finished`], every table the finish packs. The proof's bytes
    /// are the same. Production: on (off, a test's A arm: built at 8 bytes a
    /// cell, then laid out or packed as before).
    pub gpack: bool,
    /// What phase B does with the streamed chunks ([`regen::RegenMode`]):
    /// `None` reads `LAMBDA_VM_BLOCK_REGEN` when the prove starts (unset:
    /// `off`; a value it does not know refuses the prove), `Some` is chosen.
    /// Production: [`regen::production_regen`], `auto` when that knob is
    /// unset. Without live regeneration every committed table is held. The
    /// proof's bytes are the same under every mode.
    pub regen: Option<regen::RegenMode>,
    /// Phase B opens each group on a thread of its own beside the next
    /// group's argue, and under `Pinned` the openings' thread reads back
    /// through pinned staging ([`multilinear_block::PhaseBOverlap`]); the
    /// proof's bytes are the same. Production: [`phase_b_overlap_from_env`],
    /// `Pinned` by default on a card build ([`PHASE_B_OVERLAP_DEFAULT`]).
    pub phase_b_overlap: multilinear_block::PhaseBOverlap,
}

/// Stacked-polynomial commits that fell back to the host this process
/// (`multilinear::gpu::host_fallbacks`): a round-0 tree the card declined
/// (a joint run's or a polynomial's) is counted here. On a build without a
/// card every commit is counted.
pub fn host_commit_fallbacks() -> u64 {
    multilinear::gpu::host_fallbacks()
}

/// The WHIR round form's successors encoded on the host, its shift-claim
/// batches the card added, and of those the row-tiled kernel's
/// (`multilinear::gpu`'s counters): what a base-only
/// run under [`B3Rounds::Whir`] prints, so a run whose successors left the
/// card says so.
pub fn round_form_counts() -> (u64, u64, u64) {
    (
        multilinear::gpu::round_form_host_encodes(),
        multilinear::gpu::shift_claim_batches(),
        multilinear::gpu::shift_claim_tiled_batches(),
    )
}

/// Round-0 openings of coset-ordered trees served from their stacks on the
/// card, and those that re-encoded their codewords instead (a plan the card's
/// kernels do not take, or a decline: `multilinear::gpu`'s counters). What a
/// base-only run prints, so a first fold whose cosets outgrew the card's plan
/// ([`CARD_COSET_FOLD_LEVELS`]) shows as re-encodes.
pub fn coset_counts() -> (u64, u64) {
    (
        multilinear::gpu::coset_openings(),
        multilinear::gpu::coset_fallbacks(),
    )
}

/// The host's memory target, against which live regeneration's `auto` rule
/// arms ([`drop_wanted`]): `LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB`
/// ([`memory_target_knob`]; its old name, unregistered, refuses the prove,
/// [`crate::env_words`]), else the smaller of the cgroup's memory limit (v2 or v1, [`cgroup_memory`])
/// and `MemTotal`, less 10 GiB ([`memory_target_from`]) (#1013's
/// `spill_target_bytes` @ 035aef5d6). The plans, the drop rule and the
/// pressure readings compare it with the cgroup's working set, which counts
/// a one-host pair's coordinator, kept pages included: a pair's worker
/// leaves those out ([`worker_target`]) only on a host with no cgroup reading.
pub fn memory_target_bytes() -> u64 {
    target_for(
        host_memory_target_bytes(),
        PAIR_WORKER.load(std::sync::atomic::Ordering::Relaxed),
        cgroup_charge_read(),
    )
}

/// The BLAKE2B admission's memory target: it weighs what this process
/// holds, which never counts the coordinator's kept pages, so a pair's worker
/// always leaves them out ([`worker_target`]).
pub(crate) fn admission_target_bytes() -> u64 {
    target_for(
        host_memory_target_bytes(),
        PAIR_WORKER.load(std::sync::atomic::Ordering::Relaxed),
        false,
    )
}

/// Whether this process reads its cgroup's charge (the working set every
/// process of a one-host pair counts in).
fn cgroup_charge_read() -> bool {
    cgroup_memory(
        &std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default(),
        std::path::Path::new(CGROUP_ROOT),
        CgroupValue::File("memory.current"),
        CgroupValue::File("memory.usage_in_bytes"),
    )
    .is_some()
}

/// This process serves a pair's coordinator as its worker
/// ([`declare_pair_worker`]).
static PAIR_WORKER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Declares this process a pair's worker, before its first job: its BLAKE2B
/// admission (and, with no cgroup reading, every memory decision) then reads
/// [`worker_target`].
pub fn declare_pair_worker() {
    PAIR_WORKER.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The memory target of a reading: the host's, or a pair worker's
/// ([`worker_target`]) when the reading does not count the coordinator
/// (`counts_coordinator`: it compares with the cgroup's working set).
pub(crate) fn target_for(host: u64, pair_worker: bool, counts_coordinator: bool) -> u64 {
    if pair_worker && !counts_coordinator {
        worker_target(host)
    } else {
        host
    }
}

/// A pair worker's memory target: the host's less what its coordinator may
/// keep at a boundary ([`crate::alloc_purge::kept_cap`]). The worker cannot
/// see those pages (on a one-host pair they share the host); the coordinator
/// and a one-card process see their own and purge before their admissions.
pub(crate) fn worker_target(host: u64) -> u64 {
    if host == u64::MAX {
        return host;
    }
    host.saturating_sub(crate::alloc_purge::kept_cap(host))
}

/// The host's memory target, before a pair worker's reserve
/// ([`memory_target_bytes`]).
fn host_memory_target_bytes() -> u64 {
    if let Some(bytes) = memory_target_knob(|name| std::env::var(name).ok()) {
        return bytes;
    }
    if let Some(bytes) = multilinear::pinned::host_memory_bytes() {
        return memory_target_from(Some(bytes), None);
    }
    let limit = cgroup_memory(
        &std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default(),
        std::path::Path::new(CGROUP_ROOT),
        CgroupValue::File("memory.max"),
        CgroupValue::File("memory.limit_in_bytes"),
    );
    let mem_total = std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| {
        m.lines()
            .find_map(|l| l.strip_prefix("MemTotal:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            .map(|kib| kib << 10)
    });
    memory_target_from(limit, mem_total)
}

/// Whether this resident prover keeps its freed pages at a job boundary
/// ([`crate::alloc_purge::keep_pages`]), for a job that has seen `cycles`: the
/// headroom is the memory target less the host's working set (the cgroup's
/// charge less its inactive file pages: every process in it, a one-host pair's
/// other one included), or `MemAvailable` without a cgroup reading; the kept
/// pages are the allocator's resident bytes past its active ones.
pub(crate) fn retain_room(cycles: u64) -> bool {
    let target = memory_target_bytes();
    let host = HostReading::now();
    let headroom = if host.raw_charged != 0 {
        Some(target.saturating_sub(host.raw_charged.saturating_sub(host.inactive_file)))
    } else {
        mem_available()
    };
    let kept = crate::alloc_purge::stats().map_or(u64::MAX, |s| crate::alloc_purge::purgeable(&s));
    crate::alloc_purge::keep_pages(cycles, headroom, kept, target)
}

/// `MemAvailable` in `/proc/meminfo`, on Linux.
fn mem_available() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| {
        m.lines()
            .find_map(|l| l.strip_prefix("MemAvailable:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            .map(|kib| kib << 10)
    })
}

/// What this process holds now that a block's base does not take back: its
/// resident set (Linux `VmRSS`) less the allocator's freed pages still
/// resident ([`held_from`]) when the kept pages are back (`kept_returned`),
/// else the whole resident set: freed pages an admission could not return
/// count as held, not as room
/// ([`crate::alloc_purge::purge_kept_before_admission`]). 0 where the
/// resident set is not read (off Linux). The BLAKE2B_ROUND admission's base
/// is at least this (`tables::blake2b::admit`).
pub(crate) fn held_bytes_after(kept_returned: bool) -> u64 {
    held_for(
        memlog::proc_rss_bytes(),
        crate::alloc_purge::stats(),
        kept_returned,
    )
}

/// [`held_from`], the allocator's freed pages left in `rss` unless
/// `kept_returned`.
fn held_for(
    rss: Option<usize>,
    stats: Option<crate::alloc_purge::AllocStats>,
    kept_returned: bool,
) -> u64 {
    held_from(rss, stats.filter(|_| kept_returned))
}

/// `rss` less the allocator's resident bytes past its active ones (its dirty
/// pages, which the next allocations reuse, the page-locked pool's free part
/// already off: [`crate::alloc_purge::stats`]); `rss` whole without the
/// allocator's statistics, 0 without `rss`.
fn held_from(rss: Option<usize>, stats: Option<crate::alloc_purge::AllocStats>) -> u64 {
    let Some(rss) = rss else { return 0 };
    let reusable = stats.map_or(0, |s| s.resident.saturating_sub(s.active));
    rss.saturating_sub(reusable) as u64
}

/// `LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB` in `env` as bytes ([`parse_target_gib`]).
/// Its old name is not read here: set, it refuses the prove.
fn memory_target_knob(env: impl Fn(&str) -> Option<String>) -> Option<u64> {
    parse_target_gib(env("LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB"))
}

/// The memory target's knob in GiB as bytes; unset or 0 is `None` (the
/// machine's target). A word that is not a number refuses the run
/// ([`math::env_word::number_word`]).
fn parse_target_gib(value: Option<String>) -> Option<u64> {
    math::env_word::number_word::<f64>("LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB", value.as_deref())
        .unwrap_or_else(|why| panic!("{why}"))
        .filter(|g| *g > 0.0)
        .map(|gib| (gib * (1u64 << 30) as f64) as u64)
}

/// The smaller of a cgroup limit and `MemTotal`, less 10 GiB; no target
/// (`u64::MAX`) when neither is known. A v1 cgroup without a limit reads a
/// sentinel far above `MemTotal`, which the minimum discards (#1013's
/// `spill_target_from`).
fn memory_target_from(limit: Option<u64>, mem_total: Option<u64>) -> u64 {
    const MARGIN: u64 = 10 << 30;
    match (limit, mem_total) {
        (Some(limit), Some(total)) => limit.min(total),
        (Some(bytes), None) | (None, Some(bytes)) => bytes,
        (None, None) => return u64::MAX,
    }
    .saturating_sub(MARGIN)
}

/// Where the cgroup filesystem is mounted.
const CGROUP_ROOT: &str = "/sys/fs/cgroup";

/// One number of a cgroup's memory files: a file that holds just the number,
/// or one `key value` line of `memory.stat` (#1013's `CgroupValue`).
#[derive(Clone, Copy)]
enum CgroupValue<'a> {
    File(&'a str),
    Stat(&'a str),
}

impl CgroupValue<'_> {
    fn read(self, dir: &std::path::Path) -> Option<u64> {
        let (file, key) = match self {
            CgroupValue::File(file) => (file, None),
            CgroupValue::Stat(key) => ("memory.stat", Some(key)),
        };
        let text = std::fs::read_to_string(dir.join(file)).ok()?;
        match key {
            None => text.trim().parse::<u64>().ok(),
            Some(key) => text.lines().find_map(|l| {
                let (k, v) = l.split_once(' ')?;
                (k == key).then(|| v.trim().parse::<u64>().ok()).flatten()
            }),
        }
    }
}

/// A number from this process's cgroup memory files: `v2` under the unified
/// hierarchy (`memory.max`, `memory.current`, `memory.stat`'s `inactive_file`),
/// else `v1` under the memory controller (`memory.limit_in_bytes`,
/// `memory.usage_in_bytes`, `memory.stat`'s `total_inactive_file`).
/// `proc_cgroup` is `/proc/self/cgroup`, `root` the cgroup mount. Each is read
/// at the process's cgroup path, then at its hierarchy's root, which a
/// container without a cgroup namespace sees as its own cgroup. `None` where
/// neither reads as a number (v2's `max` included) (#1013's
/// `cgroup_memory`).
fn cgroup_memory(
    proc_cgroup: &str,
    root: &std::path::Path,
    v2: CgroupValue,
    v1: CgroupValue,
) -> Option<u64> {
    let at = |base: &std::path::Path, path: &str, value: CgroupValue| {
        value
            .read(&base.join(path.trim().trim_start_matches('/')))
            .or_else(|| value.read(base))
    };
    let (mut unified, mut memory) = (None, None);
    for line in proc_cgroup.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if id == "0" && controllers.is_empty() {
            unified = Some(path);
        } else if controllers.split(',').any(|c| c == "memory") {
            memory = Some(path);
        }
    }
    unified
        .and_then(|path| at(root, path, v2))
        .or_else(|| memory.and_then(|path| at(&root.join("memory"), path, v1)))
}

/// What `auto` reads of the host ([`HostReading::bytes`]) (#1013's
/// `HostReading` @ 035aef5d6, from cf253d235).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct HostReading {
    /// The process's peak resident set (`VmHWM`).
    hwm: u64,
    /// The cgroup's charge (`memory.current`, or v1's `memory.usage_in_bytes`),
    /// page cache included.
    charged: u64,
    /// Its inactive file pages (`memory.stat`'s `inactive_file`, or v1's
    /// `total_inactive_file`): the page cache the kernel reclaims first.
    inactive_file: u64,
    /// The peak and the charge as read, the page-locked pool's free part
    /// included: the memory the host really holds ([`Self::real_bytes`]).
    /// Without a pool, `hwm` and `charged` themselves.
    raw_hwm: u64,
    raw_charged: u64,
}

impl HostReading {
    fn now() -> Self {
        let hwm = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("VmHWM:"))
                    .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
                    .map(|kib| kib << 10)
            });
        let proc_cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let root = std::path::Path::new(CGROUP_ROOT);
        let charged = cgroup_memory(
            &proc_cgroup,
            root,
            CgroupValue::File("memory.current"),
            CgroupValue::File("memory.usage_in_bytes"),
        );
        let inactive_file = cgroup_memory(
            &proc_cgroup,
            root,
            CgroupValue::Stat("inactive_file"),
            CgroupValue::Stat("total_inactive_file"),
        );
        // The page-locked pool's free part is resident from its lock on, and is
        // the room the block's later allocations take: every reading of the
        // host (the drop rule's, the walk's hand-off) counts it once, as it is
        // taken ([`multilinear::pinned::unused_pool_bytes`]).
        let unused = multilinear::pinned::unused_pool_bytes();
        let (raw_hwm, raw_charged) = (hwm.unwrap_or(0), charged.unwrap_or(0));
        Self {
            hwm: raw_hwm.saturating_sub(unused),
            charged: raw_charged.saturating_sub(unused),
            inactive_file: inactive_file.unwrap_or(0),
            raw_hwm,
            raw_charged,
        }
    }

    /// The host's bytes: the larger of the peak resident set (the resident set
    /// itself is not monotone under the allocator's posture, which drops and
    /// re-faults recycled extents) and the cgroup's working set, its charge
    /// less its inactive file pages (the kubelet's measure). Page cache the
    /// kernel would give back first is not counted; active file pages are,
    /// and the target's 10 GiB margin covers them. The page-locked pool's
    /// free part is not counted either (taken off as the reading is made).
    fn bytes(&self) -> u64 {
        self.hwm
            .max(self.charged.saturating_sub(self.inactive_file))
    }

    /// [`Self::bytes`] with the page-locked pool's free part counted: what the
    /// host really holds. The netted reading forecasts as if that part will
    /// take the block's later allocations, which only the pool's own
    /// allocations can; this one is what the cgroup's limit sees. The same as
    /// [`Self::bytes`] without a pool.
    fn real_bytes(&self) -> u64 {
        self.raw_hwm
            .max(self.raw_charged.saturating_sub(self.inactive_file))
    }

    /// What the host holds now: the cgroup's working set and the allocator's
    /// resident bytes (`allocator`), the larger. Unlike [`Self::bytes`] it
    /// falls when a purge hands freed pages back.
    fn now_bytes(&self, allocator: Option<u64>) -> u64 {
        self.charged
            .saturating_sub(self.inactive_file)
            .max(allocator.unwrap_or(0))
    }
}

/// What the host really holds now ([`HostReading::real_bytes`]), for a card
/// test that sets a target against it.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn host_real_bytes_now() -> u64 {
    HostReading::now().real_bytes()
}

/// The host's bytes a drop decision weighs: its peak ([`HostReading::bytes`]),
/// or, under partial drops once they have armed (`now`), what it holds now
/// ([`HostReading::now_bytes`]): a dropped table's pages, once purged, leave
/// the reading, and later tables may stay.
fn decision_bytes(reading: &HostReading, allocator: Option<u64>, now: bool) -> u64 {
    if now {
        reading.now_bytes(allocator)
    } else {
        reading.bytes()
    }
}

/// `LAMBDA_VM_BLOCK_KEEP_CELLS_G`: partial drops' keep budget at arming, in G
/// main cells committed ([`multilinear_block::BlockRegen::keep_cells`]). Once
/// live regeneration arms, the tables phase B can rebuild that were committed
/// past it are dropped back, in rank order, so what phase B holds no longer
/// follows how far phase A got when the policy first wanted a table out.
/// Unset, empty or `off` (the default): no budget. It is a constant read
/// against today's forecast (its reserve per G cells and its target); the
/// `BLOCK REGEN keep` line says each run's arming point. Anything else refuses
/// the prove. The proof is the same.
fn block_keep_cells() -> Result<Option<u64>, Error> {
    parse_keep_cells(std::env::var(KEEP_CELLS_ENV).ok().as_deref())
}

const KEEP_CELLS_ENV: &str = "LAMBDA_VM_BLOCK_KEEP_CELLS_G";

/// `LAMBDA_VM_BLOCK_KEEP_BACK_G`: partial drops' keep budget relative to the
/// arming point, in G main cells
/// ([`multilinear_block::BlockRegen::keep_below`]): once live regeneration
/// arms, the tables phase B can rebuild that were committed in the last that
/// many cells before it are dropped back, in rank order. The arming point
/// moves between runs (the host's reading when the forecast crosses), and the
/// budget moves with it. Unset or empty: [`BLOCK_KEEP_BELOW`] (the default); a
/// G-cell count above 0: that margin; `off`: none, arming drops back nothing
/// (the rollback). Anything else refuses the prove. The proof is the same.
fn block_keep_below() -> Result<Option<u64>, Error> {
    parse_keep_below(std::env::var(KEEP_BELOW_ENV).ok().as_deref())
}

const KEEP_BELOW_ENV: &str = "LAMBDA_VM_BLOCK_KEEP_BACK_G";

/// Partial drops' keep budget relative to the arming point by default, in main
/// cells below those committed at arming ([`block_keep_below`]): about what
/// the streamed layout eight chunks ahead commits before arming beyond what it
/// does six ahead (1.08 and 1.34 G cells in two runs of the large block), so a
/// phase A that commits sooner keeps no more through phase B than it would
/// have, wherever the run arms. A block that never arms (the median) is
/// untouched.
pub const BLOCK_KEEP_BELOW: u64 = 1_300_000_000;

fn parse_keep_below(value: Option<&str>) -> Result<Option<u64>, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(Some(BLOCK_KEEP_BELOW)),
        Some("off") => Ok(None),
        Some(v) => v
            .parse::<f64>()
            .ok()
            .filter(|g| g.is_finite() && *g > 0.0)
            .map(|g| Some((g * 1e9) as u64))
            .ok_or_else(|| Error::Prover(format!("{KEEP_BELOW_ENV}={v}: off, or G cells above 0"))),
    }
}

fn parse_keep_cells(value: Option<&str>) -> Result<Option<u64>, Error> {
    match value.map(str::trim) {
        None | Some("" | "off") => Ok(None),
        Some(v) => v
            .parse::<f64>()
            .ok()
            .filter(|g| g.is_finite() && *g > 0.0)
            .map(|g| Some((g * 1e9) as u64))
            .ok_or_else(|| Error::Prover(format!("{KEEP_CELLS_ENV}={v}: off, or G cells above 0"))),
    }
}

/// The dropped bytes after which partial drops purge ([`DropPurges`]).
const DROP_PURGE_BYTES: u64 = 4 << 30;
/// The least time between two of their purges.
const DROP_PURGE_SPACING: std::time::Duration = std::time::Duration::from_secs(5);

/// Partial drops' purges: once [`DROP_PURGE_BYTES`] have been dropped since the
/// last purge, and that one was [`DROP_PURGE_SPACING`] ago, a purge on a thread
/// of its own hands the allocator's freed pages back, so the host's reading
/// falls by the dropped tables. The committer that decides never waits on it.
struct DropPurges {
    purge: fn() -> Option<crate::alloc_purge::Purge>,
    pending: std::sync::atomic::AtomicU64,
    running: std::sync::Arc<std::sync::atomic::AtomicBool>,
    last: std::sync::Mutex<Option<Instant>>,
    count: std::sync::atomic::AtomicUsize,
    micros: std::sync::atomic::AtomicU64,
    returned: std::sync::atomic::AtomicU64,
}

impl DropPurges {
    fn new(purge: fn() -> Option<crate::alloc_purge::Purge>) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            purge,
            pending: Default::default(),
            running: Default::default(),
            last: std::sync::Mutex::new(None),
            count: Default::default(),
            micros: Default::default(),
            returned: Default::default(),
        })
    }

    /// A table of `bytes` the policy dropped. Returns the purge's thread when
    /// this drop started one.
    fn dropped(self: &std::sync::Arc<Self>, bytes: u64) -> Option<std::thread::JoinHandle<()>> {
        use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
        let pending = self.pending.fetch_add(bytes, Relaxed).saturating_add(bytes);
        if pending < DROP_PURGE_BYTES {
            return None;
        }
        let spaced = self
            .last
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none_or(|t| t.elapsed() >= DROP_PURGE_SPACING);
        if !spaced || self.running.swap(true, AcqRel) {
            return None;
        }
        self.pending.store(0, Relaxed);
        let me = std::sync::Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("block-drop-purge".to_string())
            .spawn(move || {
                if let Some(purge) = (me.purge)() {
                    me.count.fetch_add(1, Relaxed);
                    me.micros.fetch_add((purge.secs * 1e6) as u64, Relaxed);
                    let returned = purge.resident_before.saturating_sub(purge.resident_after);
                    me.returned.fetch_add(returned as u64, Relaxed);
                }
                *me.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
                me.running.store(false, Release);
            });
        match spawned {
            Ok(handle) => Some(handle),
            Err(_) => {
                self.running.store(false, Release);
                None
            }
        }
    }

    /// The `BLOCK DROP` line.
    fn line(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        format!(
            "BLOCK DROP: partial · {} purges of the dropped tables' pages, {:.2} s, {:.2} GiB returned",
            self.count.load(Relaxed),
            self.micros.load(Relaxed) as f64 / 1e6,
            self.returned.load(Relaxed) as f64 / (1u64 << 30) as f64
        )
    }
}

/// The `auto` rule's reserve beside the host's bytes: what the block still
/// needs once the tables committed so far (`cells` main cells) are on the host. #1014's
/// own, inferred from the median block (BIG 565, 33.5 G cells): the finish's
/// p5 transient (25.5 GiB at its peak) and the tree's leaf programs, which
/// live through phase B (16.3 GiB at its end), ≈ 1.25 GiB per total G cells,
/// or ≈ 1.65 per G cells committed so far (the streamed share ≈ 0.76); plus
/// 6 GiB for phase B's bump and the read-back window. `per_g` is the GiB per
/// G cells committed ([`MEMORY_RESERVE_PER_G`] unless the knob retunes it,
/// [`memory_reserve_per_g`]).
fn memory_reserve_bytes(cells: u64, per_g: f64) -> u64 {
    (cells as f64 / 1e9 * per_g * (1u64 << 30) as f64) as u64 + (6 << 30)
}

/// [`memory_reserve_bytes`]'s GiB per G cells committed.
const MEMORY_RESERVE_PER_G: f64 = 1.65;

/// `LAMBDA_VM_BLOCK_MEMORY_RESERVE_PER_G`: the
/// `auto` rule's reserve per G cells committed, in GiB
/// ([`memory_reserve_bytes`]), a measurement knob for its retune (D-FINISH S4:
/// it still budgets the finish's transient S2b removed); unset, or not a finite
/// number ≥ 0, is [`MEMORY_RESERVE_PER_G`].
fn memory_reserve_per_g() -> f64 {
    parse_reserve_per_g(math::env_word::read(RESERVE_PER_G_ENV).as_deref())
}

const RESERVE_PER_G_ENV: &str = "LAMBDA_VM_BLOCK_MEMORY_RESERVE_PER_G";

/// [`RESERVE_PER_G_ENV`]'s GiB per G cells; unset is
/// [`MEMORY_RESERVE_PER_G`], and a word that is not a number refuses the run.
fn parse_reserve_per_g(value: Option<&str>) -> f64 {
    math::env_word::number_word::<f64>(RESERVE_PER_G_ENV, value)
        .unwrap_or_else(|why| panic!("{why}"))
        .unwrap_or(MEMORY_RESERVE_PER_G)
}

/// The share of the memory target ([`memory_target_bytes`]) past which the block's
/// memory is short for the allocator's purge ([`crate::alloc_purge`]): 85 %, a
/// share so it follows the host's RAM.
const PRESSURE_SHARE: (u64, u64) = (17, 20);

/// Notes memory pressure for [`crate::alloc_purge`] once the host's bytes
/// ([`HostReading::bytes`]) pass [`PRESSURE_SHARE`] of `target`, and says
/// whether they did.
///
/// ★ THE ONE WAY #1014'S PURGE DIFFERS FROM #1013'S. The module, its knob
/// (`LAMBDA_VM_ALLOC_PURGE`, `auto` by default) and its points are #1013's;
/// #1013 notes the pressure when its spill's queue budgets arm, and #1014 has
/// no budgets, so it reads the host where live regeneration decides (each
/// committed table) and once more at phase A's end. A block whose host stays
/// under the share (the median: at most 86.6 GiB against 94.1 on BIG) never
/// purges.
fn note_pressure_past(host: u64, target: u64) -> bool {
    let short = memory_short(host, target);
    if short {
        crate::alloc_purge::note_memory_pressure();
    }
    short
}

/// The line past which the block's memory is short: [`PRESSURE_SHARE`] of
/// `target`.
fn pressure_line(target: u64) -> u64 {
    let (num, den) = PRESSURE_SHARE;
    target / den * num
}

/// Whether `host` bytes are past [`PRESSURE_SHARE`] of `target`.
fn memory_short(host: u64, target: u64) -> bool {
    host > pressure_line(target)
}

/// What the allocator's purges at phase A's end and the base's end weigh in a
/// block that proves with live regeneration ([`crate::alloc_purge::has_room`]):
/// the pressure line of `target`, and the regeneration window's ceiling as
/// what the block may still add. `None` for a block without it: it purges at
/// both whenever its memory is short, as ever.
///
/// The pressure such a block notes comes from [`hand_off_need`]'s forecast of
/// the finish's growth, which is the growth of tables that stay; a block with
/// live regeneration drops them, and on a host with room its resident set
/// never comes near the line the forecast crossed.
fn no_disk_room(no_disk: bool, target: u64) -> Option<crate::alloc_purge::NoDisk> {
    no_disk.then(|| crate::alloc_purge::NoDisk {
        line: pressure_line(target),
        headroom: regen::AHEAD_CAP,
    })
}

/// The finish's growth of the resident set, from the walk's end to phase A's
/// peak, per walked cycle: BIG 660's p90 (D, at defaults) went 85.19 → 115.27
/// GiB over 612.3 M cycles (I-WFULL §4.1). The median (653) grew 12.41 GiB over
/// 298.4 M and full gas (660 D) 18.06 over 602.9 M, both under it.
const FINISH_GROWTH_PER_CYCLE: f64 = 30.08 * (1u64 << 30) as f64 / 612.3e6;

/// What a block hands back at the walk's end
/// ([`multilinear_block::BlockSpill::hand_off`]), decided once there: the
/// forecast of phase A's peak, `hwm` (the resident high-water so far) plus
/// [`FINISH_GROWTH_PER_CYCLE`] for each of the `cycles` walked, past
/// [`PRESSURE_SHARE`] of `target`; 0 when the forecast fits under it. The
/// finish is still ahead, so the parked tables are dropped before its hump
/// builds, and the hump reuses their pages.
fn hand_off_need(hwm: u64, cycles: u64, target: u64) -> u64 {
    let forecast = hwm.saturating_add((FINISH_GROWTH_PER_CYCLE * cycles as f64) as u64);
    forecast.saturating_sub(pressure_line(target))
}

/// The `auto` rule for one committed table of `bytes` packed bytes, whether
/// it is to leave the host (which arms live regeneration): the host's bytes
/// (`host`, [`HostReading::bytes`]), the reserve for the `cells` main cells
/// committed so far (this table's included) at `per_g`
/// ([`memory_reserve_bytes`]) and the table past `target` (#1013's
/// `spill_decision`, with #1014's reserve).
fn drop_wanted(
    target: u64,
    per_g: f64,
    cells: u64,
    bytes: u64,
    host: impl FnOnce() -> u64,
) -> bool {
    host()
        .saturating_add(memory_reserve_bytes(cells, per_g))
        .saturating_add(bytes)
        > target
}

/// The `auto` rule's verdict on one committed table of `bytes`, and the
/// real-memory guard's, `(rule, guard)`: the rule forecasts from `host`, the
/// netted reading ([`decision_bytes`]), with `extra` once live regeneration
/// has armed; the guard wants the table out when what the host really holds
/// ([`real_decision_bytes`]), with the table and `extra`, is already past
/// `target`. The rule takes the page-locked pool's free part as room for the
/// block's later allocations, which only the pool's own allocations can use;
/// the guard keeps the cgroup's limit in sight. Without a pool the two
/// readings are one and the rule adds its reserve to it, so the guard never
/// wants a table the rule keeps.
#[allow(clippy::too_many_arguments)]
fn auto_wants(
    reading: &HostReading,
    host: u64,
    now: bool,
    extra: u64,
    target: u64,
    per_g: f64,
    cells: u64,
    bytes: u64,
) -> (bool, bool) {
    let rule = drop_wanted(target, per_g, cells, bytes, || host.saturating_add(extra));
    let guard = real_decision_bytes(reading, now)
        .saturating_add(bytes)
        .saturating_add(extra)
        > target;
    (rule, guard)
}

/// What the host really holds, the page-locked pool's free part counted, in
/// the decision's own terms ([`decision_bytes`]): the peak
/// ([`HostReading::real_bytes`]), or under armed partial drops the cgroup's
/// working set now. Never above [`decision_bytes`] of the same reading
/// without a pool.
fn real_decision_bytes(reading: &HostReading, now: bool) -> u64 {
    if now {
        reading.raw_charged.saturating_sub(reading.inactive_file)
    } else {
        reading.real_bytes()
    }
}

/// The walk's hand-off by the real-memory guard: what the host really holds
/// at the walk's end (the peak, the pool's free part counted) past the
/// pressure line, whatever the forecast; 0 under it. Without a pool it never
/// asks more than [`hand_off_need`] of the same peak.
fn real_hand_off_need(raw_hwm: u64, target: u64) -> u64 {
    raw_hwm.saturating_sub(pressure_line(target))
}

/// The real-memory guard's account over a prove: the most the host really
/// held at a decision, and the decisions it alone made (a table out, or the
/// walk's hand-off, that the netted reading would have kept).
#[derive(Default)]
struct RealGuard {
    most: std::sync::atomic::AtomicU64,
    alone: std::sync::atomic::AtomicU64,
}

impl RealGuard {
    fn note(&self, real: u64, alone: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        self.most.fetch_max(real, Relaxed);
        if alone {
            self.alone.fetch_add(1, Relaxed);
        }
    }
}

pub(crate) const BLOCK_MAX_ROWS: usize = 1 << 21;

impl BlockOptions {
    /// Whether the finish streams the rest under its byte gate
    /// ([`Self::finish_stream`]): it needs the layout thread, the finish's
    /// cuts and KECCAK_RND built as its tables.
    pub(crate) fn rest_streams(&self) -> bool {
        self.finish_stream
            && self.layout_workers > 0
            && self.finish_cuts
            && self.finish_keccak_rnd_chunks
            && self.keccak_rnd_rows_log2 >= 5
    }

    // The peak model was calibrated for the narrow CUDA streamed finish.
    fn calibrated_memory(&self, format: &BlockFormat) -> bool {
        cfg!(feature = "cuda")
            && self.window_log2 == Some(BLOCK_WINDOW_LOG2)
            && self.rest_streams()
            && self.gpack
            && self.drop_streamed_ops
            && matches!(self.narrow, multilinear_block::Narrowing::CARD)
            && format.zf.base == BaseFormat::B3_WHIR
            && !multilinear::gpu::two_card_split_on()
            && !multilinear::gpu::two_card_levels_on()
            && !multilinear::gpu::two_card_openings()
            && !multilinear::diagnostic_word("LAMBDA_VM_NO_GPU_WHIR_COMMIT")
            && multilinear::gpu::card_memory(0).is_some()
    }

    /// Every table at most 2^21 rows, COPY at 2^20, KECCAK at 2^17,
    /// KECCAK_RND at 2^16, ECDAS at 2^17, windows of 2^20 cycles.
    pub fn production() -> Self {
        Self {
            max_rows: MaxRowsConfig::uniform(BLOCK_MAX_ROWS),
            keccak_rnd_rows_log2: BLOCK_KECCAK_RND_ROWS_LOG2,
            ecdas_rows_log2: BLOCK_ECDAS_ROWS_LOG2,
            keccak_rows_log2: BLOCK_KECCAK_ROWS_LOG2,
            copy_rows_log2: BLOCK_COPY_ROWS_LOG2,
            drop_levels: tree_drop_from_env(),
            window_log2: Some(BLOCK_WINDOW_LOG2),
            drop_streamed_ops: true,
            layout_workers: BLOCK_LAYOUT_WORKERS,
            layout_ahead: Some(BLOCK_LAYOUT_AHEAD),
            narrow: multilinear_block::Narrowing::CARD,
            upload_ahead: true,
            memlog: memlog::from_env(),
            finish_keccak_rnd_chunks: true,
            finish_cuts: true,
            finish_stream: true,
            rest_layout_bytes: Some(BLOCK_REST_LAYOUT_BYTES),
            rest_build_bytes: Some(BLOCK_REST_BUILD_BYTES),
            pack_finished: true,
            gpack: true,
            regen: regen::production_regen(),
            phase_b_overlap: phase_b_overlap_from_env(),
        }
    }
}

/// Phase B's overlap when `LAMBDA_VM_PHASE_B_OVERLAP` is unset: on a card
/// build the openings beside the next group's argue, reading back through
/// pinned staging, with the argue's streams ahead of theirs (the card's
/// stream classes default to `priority`), which is the configuration that was
/// timed; a host-only build keeps the openings in line, untimed beside an
/// argue on the same cores.
pub(crate) const PHASE_B_OVERLAP_DEFAULT: multilinear_block::PhaseBOverlap =
    if cfg!(feature = "cuda") {
        multilinear_block::PhaseBOverlap::Pinned
    } else {
        multilinear_block::PhaseBOverlap::Off
    };

/// `LAMBDA_VM_PHASE_B_OVERLAP`: [`BlockOptions::phase_b_overlap`]'s
/// production value: unset [`PHASE_B_OVERLAP_DEFAULT`], `0` off, `1` on,
/// `pinned` on with pinned read-backs.
pub(crate) fn phase_b_overlap_from_env() -> multilinear_block::PhaseBOverlap {
    phase_b_overlap_from(std::env::var("LAMBDA_VM_PHASE_B_OVERLAP").ok().as_deref())
}

/// [`phase_b_overlap_from_env`]'s reading of its variable: unset is
/// [`PHASE_B_OVERLAP_DEFAULT`], `0` off, `1` on, `pinned` on with the
/// openings' read-backs through pinned staging; another word is read as off,
/// and said once.
pub(crate) fn phase_b_overlap_from(value: Option<&str>) -> multilinear_block::PhaseBOverlap {
    use multilinear_block::PhaseBOverlap;
    match value.map(str::trim) {
        None => PHASE_B_OVERLAP_DEFAULT,
        Some("0") => PhaseBOverlap::Off,
        Some("1") => PhaseBOverlap::On,
        Some("pinned") => PhaseBOverlap::Pinned,
        Some(other) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                eprintln!("LAMBDA_VM_PHASE_B_OVERLAP={other}: 0, 1 or pinned — read as off");
            });
            PhaseBOverlap::Off
        }
    }
}

/// Phase B's overlap as [`BlockOptions::phase_b_overlap`] asks for it.
fn phase_b_overlap(options: &BlockOptions) -> multilinear_block::PhaseBOverlap {
    options.phase_b_overlap
}

/// `LAMBDA_VM_TRACE=schedstat`: phase B reads its driver thread's CPU time
/// and run-queue delay at each group turn and the readout prints them by
/// tenth of phase B ([`BlockStamps::phase_b_sched`]). A report, off by default.
pub(crate) fn phase_b_sched_from_env() -> bool {
    math::trace::on("schedstat")
}

/// The card set up (its context, its modules and its staging pools) on a
/// thread of its own as the streamed prove starts, so the first group's upload
/// does not wait for it; nothing without the card's kernels. Under the
/// two-card split (`LAMBDA_VM_TWO_CARD_SPLIT`) the second card's backend and
/// pools are made there too, after card 0's, so phase B does not wait for
/// them; off, that asks nothing of the driver. The proof is the same.
fn set_up_card() {
    if cfg!(feature = "cuda") {
        std::thread::spawn(|| {
            multilinear::gpu::set_up_device();
            head_log::card_ready();
            let _ = multilinear::gpu::two_card_split_ready();
        });
    }
}

/// BITWISE's lookups from LT's, BRANCH's and BYTEWISE's tables, counted as
/// each is built from the table's own rows and their multiplicities, with
/// BITWISE handed on after every other table, where the finish slides and
/// keeps only the streamed chunks' tails
/// ([`WindowedTraceBuilder::bitwise_from_tables`]), unless a deviation asks
/// for phase 4's count from the ops with BITWISE leading the rest
/// (`Some(false)`). The tables are the same either way; their order, and so
/// the groups and the proof's bytes, are not.
fn bitwise_from_tables_or_default(deviation: Option<bool>) -> bool {
    deviation.unwrap_or(true)
}

/// KECCAK_RND's tables handed on before every other table when the streamed
/// finish slides ([`WindowedTraceBuilder::keccak_rnd_first`]), so the card
/// commits them while the tables before them in AIR order are built, unless a
/// deviation asks for AIR order (`Some(false)`). The tables are the same; the
/// groups they are packed into, and so the proof's bytes, are not; the
/// verifier takes any partition the statement declares.
fn keccak_rnd_first_or_default(deviation: Option<bool>) -> bool {
    deviation.unwrap_or(true)
}

/// The knob of [`pages_first`].
const PAGES_FIRST_ENV: &str = "LAMBDA_VM_PAGES_FIRST";

/// Whether the streamed finish hands the page tables on right after
/// KECCAK_RND's ([`WindowedTraceBuilder::pages_first`]) when it slides: a
/// deviation's choice, else `LAMBDA_VM_PAGES_FIRST` (on by default). The
/// group the page tables fill (hundreds of them) is then committed and argued
/// early instead of near the end, so a level proved beside phase B receives
/// it while phase B still runs. The tables are the same; the groups, and so
/// the proof's bytes, are not; the verifier takes any partition the statement
/// declares.
fn pages_first(deviation: Option<bool>) -> Result<bool, Error> {
    match deviation {
        Some(on) => Ok(on),
        None => parse_pages_first(cluster::tcp::setting(PAGES_FIRST_ENV).as_deref()),
    }
}

/// `LAMBDA_VM_PAGES_FIRST`: unset, empty or `1` (the default) hands the page
/// tables on next; `0` keeps AIR order after KECCAK_RND (the rollback).
/// Anything else refuses the prove.
fn parse_pages_first(value: Option<&str>) -> Result<bool, Error> {
    match value.map(str::trim) {
        None | Some("" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(Error::Prover(format!(
            "{PAGES_FIRST_ENV}={v}: 1 (the default: the page tables next) or 0 (AIR order after \
             KECCAK_RND)"
        ))),
    }
}

/// The page tables' positions in the run's AIR order, each named for a page
/// (`PAGE…`): the positions the finish hands on after KECCAK_RND's under
/// [`pages_first`].
pub(crate) fn page_positions(airs: &VmAirs) -> Result<Vec<usize>, Error> {
    let first = first_page_index(airs)?;
    let refs = airs.air_refs();
    let range = first..first + airs.pages.len();
    for p in range.clone() {
        let name = refs.get(p).map(|air| air.name());
        if !name.is_some_and(|n| n.starts_with("PAGE")) {
            return Err(Error::Prover(format!(
                "the page tables go next, but the rest's table {p} is {name:?}"
            )));
        }
    }
    Ok(range.collect())
}

/// A measurement's knob ([`parse_keccak_rnd_arrivals`]).
const KECCAK_RND_ARRIVALS_ENV: &str = "LAMBDA_VM_KECCAK_RND_ARRIVALS";

/// `LAMBDA_VM_KECCAK_RND_ARRIVALS`: `1` logs when each KECCAK_RND table's
/// operations are all in as the windows are taken (`BLOCK KECCAK_RND
/// ARRIVALS`); unset, empty or `0` (the default) does not. It moves no byte of
/// the proof. Anything else refuses the prove.
fn parse_keccak_rnd_arrivals(value: Option<&str>) -> Result<bool, Error> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(Error::Prover(format!(
            "{KECCAK_RND_ARRIVALS_ENV}={v}: 0 (the default) or 1 (log KECCAK_RND's arrivals)"
        ))),
    }
}

/// The knob of [`stream_keccak_rnd_records`].
const STREAM_KECCAK_RND_ENV: &str = "LAMBDA_VM_STREAM_KECCAK_RND";

/// Whether KECCAK_RND's tables are handed out during the windows, each once
/// the keccak operations its rows come from are all in, held as those
/// operations for the card to fill (where the card fills KECCAK_RND,
/// [`CardFill::keccak_rnd`]), so their commits use phase A's idle card instead
/// of running back to back after the finish's header: a deviation's choice,
/// else `LAMBDA_VM_STREAM_KECCAK_RND` (on by default). `Some` when asked for
/// (`Some(true)` refuses a build that cannot stream KECCAK_RND), `None` for
/// the default, which streams where the build cuts KECCAK_RND into its tables
/// and the card fills them from their records. The tables and their
/// words are the same; their place in the hand-out, and so the groups (the
/// prover's, bound in the statement), are not. With the KECCAK_W row-range
/// fill (`LAMBDA_VM_FINISH_KECCAK_W_SPLIT`) the median and the large block's
/// phase A end 0.23 / 0.27 s sooner; alone it adds 0.27 s to the large's
/// prove, so the two are on together.
fn stream_keccak_rnd_records(deviation: Option<bool>) -> Result<Option<bool>, Error> {
    match deviation {
        Some(on) => Ok(Some(on)),
        None => parse_stream_keccak_rnd(cluster::tcp::setting(STREAM_KECCAK_RND_ENV).as_deref()),
    }
}

/// `LAMBDA_VM_STREAM_KECCAK_RND`: unset or empty is the default (handed out
/// during the windows where the card fills KECCAK_RND, `None`); `1` asks for it
/// (`Some(true)`), `0` builds KECCAK_RND at the finish (the rollback,
/// `Some(false)`). Anything else refuses the prove.
fn parse_stream_keccak_rnd(value: Option<&str>) -> Result<Option<bool>, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some("1") => Ok(Some(true)),
        Some("0") => Ok(Some(false)),
        Some(v) => Err(Error::Prover(format!(
            "{STREAM_KECCAK_RND_ENV}={v}: 1 (the default: KECCAK_RND handed out during the \
             windows) or 0 (built at the finish)"
        ))),
    }
}

/// The knob of [`own_keccak_rnd_groups`].
const KECCAK_RND_OWN_GROUPS_ENV: &str = "LAMBDA_VM_KECCAK_RND_OWN_GROUPS";

/// Whether KECCAK_RND's streamed tables are packed into groups of their own
/// ([`OwnGroups`]) instead of among the other streamed chunks in arrival order:
/// a deviation's choice, else `LAMBDA_VM_KECCAK_RND_OWN_GROUPS` (on by
/// default). Among the 2^21-row chunks the 2^16-row tables stack worse than in
/// groups of their own (four a group, as the finish's are packed), and each
/// stacked polynomial more costs phase B its opening: on by default, the
/// large block's phase B 0.21 s and its prove 0.26 s shorter (the median's
/// prove 0.09 s), three stacked polynomials fewer. Only with KECCAK_RND
/// streamed ([`stream_keccak_rnd_records`]). The tables and their words are the
/// same; the groups (the prover's, bound in the statement) are not.
fn own_keccak_rnd_groups(deviation: Option<bool>) -> Result<bool, Error> {
    match deviation {
        Some(on) => Ok(on),
        None => {
            parse_own_keccak_rnd_groups(cluster::tcp::setting(KECCAK_RND_OWN_GROUPS_ENV).as_deref())
        }
    }
}

/// `LAMBDA_VM_KECCAK_RND_OWN_GROUPS`: unset, empty or `1` (the default) packs
/// KECCAK_RND's streamed tables in groups of their own; `0` among the other
/// streamed chunks (the rollback). Anything else refuses the prove.
fn parse_own_keccak_rnd_groups(value: Option<&str>) -> Result<bool, Error> {
    match value.map(str::trim) {
        None | Some("" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(Error::Prover(format!(
            "{KECCAK_RND_OWN_GROUPS_ENV}={v}: 1 (the default: KECCAK_RND's streamed tables in \
             groups of their own) or 0 (among the streamed chunks)"
        ))),
    }
}

/// The knob of [`rest_airs_beside`].
const REST_AIRS_BESIDE_ENV: &str = "LAMBDA_VM_REST_AIRS_BESIDE";

/// Whether the streamed rest builds the run's AIR set on a thread of its own
/// while the KECCAK_RND tables handed on first are laid out with their own
/// AIRs ([`lay_out_rest_streamed`]), so they reach the packer as the finish
/// hands them on rather than once the whole set exists: a deviation's choice,
/// else `LAMBDA_VM_REST_AIRS_BESIDE` (on by default). The AIRs, the tables,
/// their order and the proof's bytes are the same either way. On the large
/// block it takes the AIR set's ≈ 0.4 s off the first KECCAK_RND table's way to
/// the card: phase A −0.26 s, the median's unchanged.
fn rest_airs_beside(deviation: Option<bool>) -> Result<bool, Error> {
    match deviation {
        Some(on) => Ok(on),
        None => parse_rest_airs_beside(cluster::tcp::setting(REST_AIRS_BESIDE_ENV).as_deref()),
    }
}

/// `LAMBDA_VM_REST_AIRS_BESIDE`: unset, empty or `1` (the default) builds the
/// AIR set beside the first KECCAK_RND tables; `0` builds it before the rest's
/// first table (the rollback). Anything else refuses the prove.
fn parse_rest_airs_beside(value: Option<&str>) -> Result<bool, Error> {
    match value.map(str::trim) {
        None | Some("" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(Error::Prover(format!(
            "{REST_AIRS_BESIDE_ENV}={v}: 1 (the default: built beside the first KECCAK_RND \
             tables) or 0 (the AIR set before the rest's first table)"
        ))),
    }
}

/// How the rest's layout bytes ([`BlockOptions::rest_layout_bytes`]) bound
/// the rest, for the harnesses' `BLOCK REST LAYOUT CONFIG` line: waves of
/// them where the rest is laid out in waves, and the streamed finish's gate
/// where it slides (`slide`: the streamed finish builds each of the rest's
/// tables as soon as the byte gate admits it,
/// [`WindowedTraceBuilder::slide_rest`]), which has no waves.
#[cfg(test)]
pub(crate) fn rest_layout_label(options: &BlockOptions, slide: bool) -> String {
    let mib = |b: usize| format!("{} MiB", b >> 20);
    match (options.rest_streams() && slide, options.rest_layout_bytes) {
        (true, Some(b)) => format!("a gate of {}, sliding (no waves)", mib(b)),
        (true, None) => "no gate, sliding (no waves)".to_string(),
        (false, Some(b)) => format!("waves of {}", mib(b)),
        (false, None) => "waves of all at once".to_string(),
    }
}

/// The families whose tables the card fills from the records their rows come
/// from ([`block_card_fill`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CardFill {
    /// Each KECCAK_RND table the finish cuts, from its keccak operations
    /// ([`WindowedTraceBuilder::card_fill_keccak_rnd`]).
    pub(crate) keccak_rnd: bool,
    /// Each full streamed CPU chunk, from the executor's logs of its cycles,
    /// while the host has room ([`WindowedTraceBuilder::card_fill_streamed`]).
    pub(crate) cpu: bool,
    /// Each full streamed chunk of these families, from its rows (SHIFT's
    /// ops), under the same room rule ([`WindowedTraceBuilder::card_fill_streamed_rows`]).
    pub(crate) rows: RowFamilies,
}

impl CardFill {
    /// The families the card fills.
    const NAMES: [&'static str; 3] = ["keccak_rnd", "cpu", "shift"];

    /// Every family.
    const EVERY: Self = Self {
        keccak_rnd: true,
        cpu: true,
        rows: RowFamilies::ALL,
    };

    /// Unset or empty: every family (KECCAK_RND, CPU and the row families) in a build with the card's kernels (the `cuda` feature),
    /// nothing in one without, where every fill from records would be the
    /// host's.
    const DEFAULT: Self = Self {
        keccak_rnd: cfg!(feature = "cuda"),
        cpu: cfg!(feature = "cuda"),
        rows: if cfg!(feature = "cuda") {
            RowFamilies::ALL
        } else {
            RowFamilies::NONE
        },
    };

    /// Whether any streamed family is asked of the card.
    fn streamed(self) -> bool {
        self.cpu || self.rows.any()
    }

    /// Each family's flag, in [`Self::NAMES`] order.
    fn flags(&mut self) -> [&mut bool; 3] {
        [&mut self.keccak_rnd, &mut self.cpu, &mut self.rows.shift]
    }

    fn name(mut self) -> String {
        let on = self.flags().map(|on| *on);
        let names: Vec<&str> = Self::NAMES
            .iter()
            .zip(on)
            .filter_map(|(name, on)| on.then_some(*name))
            .collect();
        if names.is_empty() {
            "off".to_string()
        } else {
            names.join(",")
        }
    }
}

/// `LAMBDA_VM_BLOCK_CARD_FILL`: `on` has the card fill every family's tables
/// ([`CardFill`]: KECCAK_RND, CPU and the row families) from the
/// records their rows come from as their groups upload them, `off` none (the
/// host builds every table). Unset or empty is [`CardFill::DEFAULT`]: every
/// family in a build with the card's kernels, nothing without. Where the card
/// declines the room, a host reader fills them on the host. The tables' words,
/// and so the proof's bytes, are the same. Anything else refuses the prove.
pub(crate) fn block_card_fill() -> Result<CardFill, Error> {
    parse_card_fill(cluster::tcp::setting("LAMBDA_VM_BLOCK_CARD_FILL").as_deref())
}

/// [`block_card_fill`]'s reading of its variable.
fn parse_card_fill(value: Option<&str>) -> Result<CardFill, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(CardFill::DEFAULT),
        Some("off") => Ok(CardFill::default()),
        Some("on") => Ok(CardFill::EVERY),
        Some(v) => Err(Error::Prover(format!(
            "LAMBDA_VM_BLOCK_CARD_FILL={v}: off (the host builds every table) or on (the card \
             fills every family it can)"
        ))),
    }
}

/// Whether the streamed CPU and row-family chunks may be held as their records,
/// and why not when they may not. They need the card asked for at least one
/// such family (`asked`), and G-pack's narrow chunks of a build that drops
/// its streamed ops (`narrow_dropping`). And they need a way off the host:
/// parked records drop only under live regeneration, so without it (a store,
/// or regeneration off) every one admitted would stay resident to the prove's
/// end, which no room rule bounds on a block that arms. Records kept on purpose
/// (a test's [`Deviations::records_keep`], `keep_records`) are undroppable by
/// design: the A/B control.
fn records_admission(
    asked: bool,
    narrow_dropping: bool,
    keep_records: bool,
    live_regen: bool,
) -> Result<(), &'static str> {
    if !asked {
        Err("off")
    } else if !narrow_dropping {
        Err("off (not a narrow build that drops its streamed ops)")
    } else if !keep_records && !live_regen {
        Err("off (parked records drop only under live regeneration, and it is off)")
    } else {
        Ok(())
    }
}

/// The most window walkers `LAMBDA_VM_BLOCK_WALKERS` takes. Nothing is sized
/// by it: the walk's channels and permits take the run's own count. Each
/// walker past the default holds one more window in flight and its own lookup
/// histogram (about 0.2 GiB on the largest blocks).
const MAX_WALKERS: usize = 8;

/// The walkers a run takes when `LAMBDA_VM_BLOCK_WALKERS` is unset: the most
/// whose memory was measured on the largest blocks.
const DEFAULT_WALKERS: usize = 6;

/// The walkers `auto` takes below the fifth walker's thread threshold.
const AUTO_SMALL_WALKERS: usize = 4;

/// The hardware threads from which [`walkers_for_threads`] takes a fifth
/// walker.
const FIFTH_WALKER_THREADS: usize = 24;

/// The walkers `LAMBDA_VM_BLOCK_WALKERS=auto` takes on a process that sees
/// `threads` hardware threads: five from [`FIFTH_WALKER_THREADS`] on, else
/// [`AUTO_SMALL_WALKERS`]. Beside a fifth walker the executor paces the windows
/// on a large box; below, the walkers would take the threads the rest of the
/// build needs.
fn walkers_for_threads(threads: usize) -> usize {
    if threads >= FIFTH_WALKER_THREADS {
        5
    } else {
        AUTO_SMALL_WALKERS
    }
}

/// The hardware threads this process sees (a container's quota honoured),
/// one when unknown.
fn hardware_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// `LAMBDA_VM_BLOCK_WALKERS`: unset or empty walks the run's windows on
/// [`DEFAULT_WALKERS`] threads, each window from the bytes it touches as they
/// stood before it ([`parallel::walk_windows`]); `auto` on as many as
/// [`walkers_for_threads`] gives the process; `1` to [`MAX_WALKERS`] on that
/// many; `0` on one thread, the walk before the walkers (the rollback). The
/// tables and their order are the same. Anything else refuses the prove.
fn block_walkers() -> Result<usize, Error> {
    let value = cluster::tcp::setting("LAMBDA_VM_BLOCK_WALKERS");
    let threads = hardware_threads();
    let walkers = parse_walkers_on(value.as_deref(), threads)?;
    if value.as_deref().map(str::trim) == Some("auto") {
        eprintln!(
            "★ BLOCK WALKERS RULE: auto: {walkers} walkers on {threads} hardware threads \
             (5 from {FIFTH_WALKER_THREADS} on, else {AUTO_SMALL_WALKERS}) (LAMBDA_VM_BLOCK_WALKERS)"
        );
    }
    Ok(walkers)
}

/// [`block_walkers`] of the knob's value, on this process's threads.
#[cfg(test)]
fn parse_walkers(value: Option<&str>) -> Result<usize, Error> {
    parse_walkers_on(value, hardware_threads())
}

/// [`block_walkers`] of the knob's value on a process that sees `threads`
/// hardware threads.
fn parse_walkers_on(value: Option<&str>, threads: usize) -> Result<usize, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(DEFAULT_WALKERS),
        Some("auto") => Ok(walkers_for_threads(threads)),
        Some("0") => Ok(0),
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=MAX_WALKERS).contains(n))
            .ok_or_else(|| {
                Error::Prover(format!(
                    "LAMBDA_VM_BLOCK_WALKERS={v}: 0 (one walker), 1 to {MAX_WALKERS} walkers, or \
                     auto (by the hardware threads)"
                ))
            }),
    }
}

/// The rest's layout bytes ([`BlockOptions::rest_layout_bytes`]). On the
/// streamed finish that slides (production) they are its byte gate's budget:
/// what the rest holds built and not yet placed, or building, so they bound
/// the host memory the finish adds. A family's first table is admitted on an
/// estimate of eight bytes a cell, so a smaller gate, or a build cap under it,
/// starts the rest's tables one after another as earlier ones end; at 8 GiB,
/// building up to the gate, they start as the packer needs them. Where the
/// rest is laid out in waves (the finish not streamed, or not sliding) they
/// bound the rows each wave transposes: each transposition is parallel within
/// its table, so a wave of a few tables keeps the cores busy while bounding
/// the copies in flight.
pub const BLOCK_REST_LAYOUT_BYTES: usize = 8 << 30;

/// The estimated bytes of the rest's tables the sliding finish builds at once
/// by default ([`BlockOptions::rest_build_bytes`]): the gate's
/// [`BLOCK_REST_LAYOUT_BYTES`], so the gate alone bounds what builds.
pub const BLOCK_REST_BUILD_BYTES: usize = 8 << 30;

/// `BLOCK_WHIR_REST_BUILD=<MiB>`: the real-block tests' choice of
/// [`BlockOptions::rest_build_bytes`]; unset leaves production's
/// ([`BLOCK_REST_BUILD_BYTES`]). Anything but a positive MiB count is an
/// error; the gate's own budget is no cap beyond the gate.
#[cfg(test)]
fn parse_rest_build(value: Option<&str>) -> Result<Option<usize>, String> {
    match value.map(str::trim) {
        None => Ok(None),
        Some(mib) => match mib.parse::<usize>() {
            Ok(mib) if mib > 0 => Ok(Some(mib << 20)),
            _ => Err(format!("BLOCK_WHIR_REST_BUILD={mib}: a positive MiB count")),
        },
    }
}

/// `BLOCK_WHIR_REST_LAYOUT=all|<MiB>` and `BLOCK_WHIR_REST_BUILD=<MiB>`: the
/// real-block tests' choice of [`BlockOptions::rest_layout_bytes`] and
/// [`BlockOptions::rest_build_bytes`]; unset leaves the production ones.
#[cfg(test)]
pub(crate) fn rest_layout_from_env(options: &mut BlockOptions) {
    match parse_rest_build(std::env::var("BLOCK_WHIR_REST_BUILD").ok().as_deref()) {
        Ok(Some(bytes)) => options.rest_build_bytes = Some(bytes),
        Ok(None) => {}
        Err(e) => panic!("{e}"),
    }
    match std::env::var("BLOCK_WHIR_REST_LAYOUT")
        .as_deref()
        .map(str::trim)
    {
        Ok("all") => options.rest_layout_bytes = None,
        Ok(mib) => match mib.parse::<usize>() {
            Ok(mib) if mib > 0 => options.rest_layout_bytes = Some(mib << 20),
            _ => panic!("BLOCK_WHIR_REST_LAYOUT={mib}: all or a positive MiB count"),
        },
        Err(_) => {}
    }
}

/// `BLOCK_WHIR_NARROW=wide|card|host`: the real-block tests' choice of
/// [`BlockOptions::narrow`]; `None` leaves the production one.
#[cfg(test)]
pub(crate) fn narrow_from_env() -> Option<multilinear_block::Narrowing> {
    use multilinear_block::Narrowing;
    match std::env::var("BLOCK_WHIR_NARROW").as_deref().map(str::trim) {
        Ok("wide") => Some(Narrowing::Wide),
        Ok("card") => Some(Narrowing::CARD),
        Ok("host") => Some(Narrowing::Host),
        Ok(other) => panic!("BLOCK_WHIR_NARROW={other}: wide, card or host"),
        Err(_) => None,
    }
}

/// `BLOCK_WHIR_KECCAK_LOG2=k` (0..=[`BLOCK_KECCAK_MAX_VARS`]) and
/// `BLOCK_WHIR_COPY_LOG2=k` (0..=[`BLOCK_COPY_MAX_VARS`]): the real-block
/// tests' KECCAK and COPY cuts, to force a split on a block whose tables
/// fit one; unset leaves the production ones.
#[cfg(test)]
pub(crate) fn chunk_cuts_from_env(options: &mut BlockOptions) {
    for (name, cap, rows_log2) in [
        (
            "BLOCK_WHIR_KECCAK_LOG2",
            BLOCK_KECCAK_MAX_VARS,
            &mut options.keccak_rows_log2,
        ),
        (
            "BLOCK_WHIR_COPY_LOG2",
            BLOCK_COPY_MAX_VARS,
            &mut options.copy_rows_log2,
        ),
    ] {
        if let Ok(v) = std::env::var(name) {
            match v.trim().parse() {
                Ok(k) if k <= cap => *rows_log2 = k,
                _ => panic!("{name}={v}: 0..={cap}"),
            }
        }
    }
}

/// The chunked tables' heights a statement states, for the real-block
/// readouts: `KECCAK 1 × [14] · KECCAK_RND 4 × [16, 16, 16, 16] · …`.
#[cfg(test)]
pub(crate) fn chunked_census(counts: &TableCounts, table_num_vars: &[u8]) -> String {
    chunked_table_ranges(counts)
        .into_iter()
        .map(|(name, range, _)| {
            let heights = &table_num_vars[range];
            format!("{name} {} × {heights:?}", heights.len())
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Cycles a streamed prove collects at a time: half a CPU instance at 2^21, so
/// every chunk is handed to phase A within a window of completing.
pub const BLOCK_WINDOW_LOG2: usize = 20;

/// Threads a streamed prove lays its chunks out on
/// ([`BlockOptions::layout_workers`]). Three workers with two chunks ahead
/// bound the median block's windows: the layout thread stayed blocked handing
/// chunks on, and the accumulator waited on it. Six with five ahead leave the
/// walker to set the pace (ZEN5 020, P1 median: phase A −2.32 s against
/// three, peak RSS no higher). The groups and the proof bytes are the same at
/// any count. `BLOCK_WHIR_LAYOUT_WORKERS` overrides it in the tree harness
/// and the CLI.
pub const BLOCK_LAYOUT_WORKERS: usize = 6;

/// Streamed chunks laid out (or in the making) and not yet packed, beyond the
/// one the inline layout holds ([`BlockOptions::layout_ahead`]): one per
/// worker of [`BLOCK_LAYOUT_WORKERS`] and three more, so the workers go on
/// while the in-order packer waits for a slow chunk (one per worker held the
/// walk back once the windows were walked on several threads). What the extra
/// chunks would add to phase B's holding, the keep budget takes back
/// ([`BLOCK_KEEP_BELOW`]). `BLOCK_WHIR_LAYOUT_AHEAD` overrides it.
pub const BLOCK_LAYOUT_AHEAD: usize = 8;

/// A block proved in one proof.
///
/// The verifier reads the proof under the block's forked schedule.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct BlockWhirProof {
    pub proof: MultiProof<F, E>,
    /// Each table's height in variables, in [`VmAirs::air_refs`] order.
    pub table_num_vars: Vec<u8>,
    pub runtime_page_ranges: Vec<RuntimePageRange>,
    pub table_counts: TableCounts,
    pub public_output: Vec<u8>,
    pub num_private_input_pages: usize,
    /// The groups, each its tables' indices in [`VmAirs::air_refs`] order, in
    /// the order the group stacks them. The prover's choice — a streamed prove
    /// packs tables as they arrive — bound in the statement before any root
    /// ([`absorb_block`]); the verifier checks it is a partition and rebuilds
    /// each group's stack from it under its own stack cap. The proof's tables
    /// are in this order.
    pub groups: Vec<Vec<u32>>,
    /// The prepared openings ([`group_stacks`]), one per group that holds a
    /// prepared table, in group order.
    pub prepared: Vec<multilinear::stacked_eval::StackedProof<F, E>>,
    /// Under [`ArgueFormat::Batched`], each group's batched argue, in group
    /// order, and `proof.tables` is empty; under [`ArgueFormat::PerTable`],
    /// empty. Which one a verifier reads is its format's, never the proof's.
    pub argues: Vec<BatchedArgue<E>>,
    /// Every carried stacked polynomial's commit-time out-of-domain answer, in
    /// polynomial order: one per stacked polynomial of every group (one per
    /// root of `proof.roots` unless a group's run shares one round-0 tree,
    /// `ZfFormat::whir_trees`), absorbed after the roots and before the
    /// block's first challenge, and each carried into its chain
    /// (`stark::multilinear_block::commit_ood_point`). The verifier refuses
    /// any other count.
    pub commit_ood: Vec<FieldElement<E>>,
    /// The retired fused memory tables' counts (MEM_LOAD, MEM_STORE): a
    /// field of the statement's encoding, absorbed nowhere, which the
    /// verifier refuses unless `[0, 0]` ([`fused_tables`]).
    pub fused_memory: [u64; 2],
    /// The word memory format's tables: how many of each family
    /// ([`WORD_TABLES`]) the block holds, after BYTEWISE's in
    /// [`VmAirs::air_refs`] order, absorbed into the statement after the table
    /// counts ([`fused_statement_words`]). The call tables and the local part
    /// follow.
    pub word_memory: [u64; 7],
    /// The call tables the block holds ([`crate::call_tables`]): `[id,
    /// tables]` a kind, in increasing order of id, after CPU32's tables in
    /// [`VmAirs::air_refs`] order. Absorbed into the statement after the word
    /// counts ([`crate::call_tables::call_tables_of`]).
    pub call_tables: Vec<[u64; 2]>,
    /// Every group's local argue, in group order, under
    /// [`BlockFormat::local_lookups`] (the default format); empty under a
    /// format without local lookups. A verifier reads it under its own
    /// format, never the proof's: any other count is refused.
    pub local: LocalArgues,
    /// Route 2 on the two-machine pair: per class K, C, W, E, F the count of
    /// trailing groups the terminal owner committed ([`slot_plan::split_labels`]);
    /// `None` for one machine (never all zero). Absorbed after the groups when
    /// present.
    pub split: Option<slot_plan::Split>,
}

/// Every group's local argue, in group order (empty for a group with no
/// local interaction): what a proof under [`BlockFormat::local_lookups`]
/// carries in [`BlockWhirProof::local`].
pub type LocalArgues = Vec<LocalArgue<E>>;

/// Where a block's prove spent its time, for the readout. Seconds.
#[derive(Clone, Debug, Default)]
pub struct BlockStamps {
    pub execute: f64,
    pub build: f64,
    /// KECCAK_RND split, AIRs, transposition and layouts.
    pub prep: f64,
    pub phase_a: f64,
    pub phase_b: f64,
    pub tables: usize,
    pub cells: usize,
    pub groups: Vec<GroupStamps>,
    /// The trace build's phase ends and each phase-5 generator's finish,
    /// seconds into the build.
    pub build_marks: Vec<(String, f64)>,
    /// Phase B's first-round trees: `open_many` calls served from the kept
    /// tops and the leaves re-hashed for them. A revived commitment never
    /// builds a device tree, so nothing re-commits.
    pub top_paths: (u64, u64),
    /// Of those, for codewords on the card: `(calls, seconds)` re-hashed on
    /// the card, and on the host (the fallback).
    pub top_routes: ((u64, f64), (u64, f64)),
    /// The levels the retired trees dropped (on the card · on the host).
    pub drop_levels: Option<multilinear::whir_commit::TreeDrop>,
    /// Phase B's openings, by host stage (`LAMBDA_VM_BASE_SPLIT=1`, else
    /// empty): the WHIR chains' six stages, their query split, and the kept-top
    /// paths' gather and re-hash, seconds on the prover's thread.
    pub open_split: Vec<(&'static str, f64)>,
    /// A streamed build: when its windows were all collected (seconds since
    /// the build started) and how many chunks they handed out.
    pub streamed: (f64, usize),
    /// A streamed build's windows: the walk, the routing and the streamed
    /// chunks' generation, summed.
    pub windows: WindowStamps,
    /// The prepared commitments: how many, and the seconds deriving them.
    pub prepared: (usize, f64),
    /// A streamed build's layout: its threads, its marks (seconds since the
    /// prove started), when each group closed, the seconds the packer waited
    /// on phase A and the seconds laying out chunks, summed over threads.
    pub layout: LayoutStamps,
    /// A streamed build's producer: what each of its threads waited on.
    pub producer: ProducerStamps,
    /// A streamed build's executor thread: its own work apart from its waits.
    pub executor: ExecutorStamps,
    /// How phase A held the committed columns, and the narrow tables phase B
    /// widened on the host, `(tables, cells)`: a device path widens on the
    /// card.
    pub narrow: multilinear_block::Narrowing,
    pub host_widens: (u64, u64),
    /// Tables filled from their records ([`block_card_fill`]) during the
    /// prove: `(on the card, on the host)`.
    pub records_fills: (u64, u64),
    /// Under `LAMBDA_VM_TRACE=uploads`, the group uploads' tables timed
    /// on the card during the prove (`multilinear::records::upload_times`):
    /// `((packed tables, copy and widen s), (records tables, copy and fill s))`.
    pub upload_times: ((u64, f64), (u64, f64)),
    /// With [`BlockOptions::memlog`]: every memory term when the proof is
    /// done, bytes; empty without.
    pub mem_terms: Vec<(&'static str, usize)>,
    /// With live regeneration: the rule it decided by, and the largest host
    /// reading it decided on (the `BLOCK DROPS` line).
    pub drops: Option<String>,
    /// With live regeneration: the decisions the real-memory guard alone made
    /// ([`auto_wants`], [`real_hand_off_need`]); 0 without a pool.
    pub real_guard_alone: u64,
    /// With [`BlockOptions::regen`] set to regenerate: what the regenerator
    /// did, and its `BLOCK REGEN` lines (printed as phase B ends, not in
    /// [`Self::report`]).
    pub regen: Option<regen::RegenStamps>,
    /// A streamed build's `BLOCK HEAD` lines ([`head_log`], printed as phase A
    /// ends, not in [`Self::report`]); empty unless the head was stamped.
    pub head: Vec<String>,
    /// A streamed prove's phase B in unix seconds, (start, end), and the order
    /// it took the groups in: what a sampler's samples and another thread's
    /// stamps are placed against. Empty without a streamed prove.
    pub phase_b_unix: Option<(f64, f64)>,
    pub phase_b_order: Vec<usize>,
    /// Phase B ran with its overlap on ([`BlockOptions::phase_b_overlap`]).
    pub phase_b_overlap: bool,
    /// Its openings' thread read back through pinned staging (`Pinned`).
    pub phase_b_pinned: bool,
    /// The openings' threads' read-backs during phase B, `(through pinned
    /// staging, the stream's own way)`, and the bytes the pinned buffers held
    /// at its end.
    pub background_readbacks: (u64, u64, u64),
    /// Phase B stamped its driver thread's schedstat a group turn
    /// ([`phase_b_sched_from_env`]; each group's [`GroupStamps::sched_b`]).
    pub phase_b_sched: bool,
    /// The page-locked pool at phase A's end, when it is asked for
    /// ([`multilinear::pinned`]).
    pub pinned: Option<multilinear::pinned::Stats>,
}

/// A streamed build's layout, for the readout ([`BlockStamps::layout`]).
#[derive(Clone, Debug, Default)]
pub struct LayoutStamps {
    pub workers: usize,
    pub marks: Vec<(&'static str, f64)>,
    pub closed_at: Vec<f64>,
    /// The packer closed its open group ahead of BITWISE
    /// ([`close_before_bitwise`]).
    pub closed_before_bitwise: bool,
    pub blocked: f64,
    pub chunks: f64,
    /// The rest's five slowest tables to lay out and its first in AIR order.
    pub slowest: Vec<(String, f64)>,
    /// The most streamed chunks laid out (or in the making) and not yet
    /// packed at once, under [`BlockOptions::layout_ahead`].
    pub ahead_most: usize,
    /// The rest's tables laid out narrow from the finish's packed columns
    /// ([`BlockOptions::pack_finished`]): how many, and their packed bytes.
    pub packed_rest: (usize, usize),
    /// The rest's tables laid out as the records their rows come from, for
    /// the card to fill ([`block_card_fill`]): how many, and the records'
    /// bytes.
    pub records_rest: (usize, usize),
    /// Each table of the rest in AIR order: its name, when its layout ended
    /// (seconds since the prove started) and its group.
    pub rest_tables: Vec<(String, f64, usize)>,
    /// Names and padded heights from the host-only trace build oracle.
    #[cfg(test)]
    pub host_only_heights: Vec<(String, usize)>,
    /// G-pack ([`BlockOptions::gpack`]): whether it was on, and its counts
    /// from the block's start to phase A's end (`tables::gpack::counts_since`):
    /// the block's own, plus any block built beside it in the process.
    pub gpack: (bool, [usize; 4]),
}

/// What a streamed build's producer threads waited on, seconds summed over
/// the windows (the workers' summed over the workers), for the readout
/// ([`BlockStamps::producer`]): the executor sending a window to the walk, the
/// walker waiting for a window and sending it on, the accumulator waiting for
/// a walked window and sending a chunk to the layout, the layout handing a
/// chunk to its workers, and the workers waiting for a permit and for a chunk.
/// A measurement; it changes nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProducerStamps {
    pub executor_send: f64,
    pub walker_recv: f64,
    pub walker_send: f64,
    pub accumulator_recv: f64,
    pub accumulator_send: f64,
    pub layout_send: f64,
    pub worker_permit: f64,
    pub worker_recv: f64,
}

/// The block prove's interpreter and whether it runs in record mode, from
/// `LAMBDA_VM_EXEC_ENGINE` and `LAMBDA_VM_EXEC_HISTORY`, the build having
/// `walkers` walkers. In record mode the fast engine keeps the walk's access
/// history and writes it beside each window's logs; the walkers read it
/// instead of a lean pass's entries, the executor's window-start snapshots and
/// window states ([`parallel::walk_windows_from_history`]). The tables are the
/// same either way.
///
/// - Both unset (or empty): record mode on the fast engine, the default.
/// - `LAMBDA_VM_EXEC_HISTORY=0`: no record mode, on the engine
///   `LAMBDA_VM_EXEC_ENGINE` names, the reference when it is unset (the walk
///   from the lean pass's entries).
/// - `LAMBDA_VM_EXEC_ENGINE=reference`, the history unset: no record mode.
/// - `LAMBDA_VM_EXEC_HISTORY=1`: record mode, refused on the reference engine
///   and without walkers.
/// - No walkers (`LAMBDA_VM_BLOCK_WALKERS=0`), the history unset: no record
///   mode, on the engine named (the reference when unset).
///
/// Any other value of either refuses the prove.
pub(crate) fn exec_mode(walkers: usize) -> Result<(EngineKind, bool), Error> {
    exec_mode_from(
        cluster::tcp::setting(executor::vm::engine::ENGINE_KNOB).as_deref(),
        cluster::tcp::setting("LAMBDA_VM_EXEC_HISTORY").as_deref(),
        walkers,
    )
}

/// `LAMBDA_VM_POOL_EXEC_LOGS=1`: the executor writes each window's logs into a
/// buffer from the page-locked pool (`LAMBDA_VM_PINNED_POOL_GIB`), handed to it
/// before the window ([`executor::vm::engine::Engine::recycle`]), so the CPU
/// table's logs go up to the card at both of their uploads (phase A's commit,
/// phase B's argue) from page-locked memory, with no staging copy. A buffer
/// the pool cannot give is pageable, as today's, and counted so
/// ([`ExecutorStamps`]). Off by default and for any word but `1`; a no-op
/// without a locked pool or on the reference engine; the same logs, so the
/// same bytes. Read once a process.
pub const POOL_EXEC_LOGS_ENV: &str = "LAMBDA_VM_POOL_EXEC_LOGS";

/// A test's [`pool_exec_logs`], process wide (0 the knob, 1 off, 2 on).
static POOL_EXEC_LOGS_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`pool_exec_logs`] forced for the whole process (`None`
/// restores the knob). A test that sets it runs alone.
#[doc(hidden)]
pub fn set_pool_exec_logs_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    POOL_EXEC_LOGS_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`POOL_EXEC_LOGS_ENV`] is on (or a test's override).
pub fn pool_exec_logs() -> bool {
    match POOL_EXEC_LOGS_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or(POOL_EXEC_LOGS_ENV, true))
}

/// An empty log buffer of `capacity` logs, from the page-locked pool when it
/// is locked and has the room, pageable otherwise: a buffer the executor
/// writes a window into. From the pool's arena for the executor's buffers
/// ([`multilinear::pinned::with_pinned_logs`]): each run's executor is a new
/// thread, which a shared arena would bind elsewhere than the last run's, so
/// the windows freed by one run would sit in an arena the next never asks and
/// the pool would run out by the second run.
pub(crate) fn pooled_log_buffer(capacity: usize) -> Vec<executor::vm::logs::Log> {
    multilinear::pinned::with_pinned_logs(
        capacity * std::mem::size_of::<executor::vm::logs::Log>(),
        || Vec::with_capacity(capacity),
    )
}

/// [`exec_mode`] of the two variables' values.
fn exec_mode_from(
    engine: Option<&str>,
    history: Option<&str>,
    walkers: usize,
) -> Result<(EngineKind, bool), Error> {
    let engine = match engine.map(str::trim) {
        None | Some("") => None,
        named => Some(EngineKind::from_value(named).map_err(Error::Execution)?),
    };
    match parse_exec_history(history)? {
        Some(false) => Ok((engine.unwrap_or(EngineKind::Reference), false)),
        Some(true) => {
            if engine == Some(EngineKind::Reference) {
                return Err(Error::Prover(
                    "LAMBDA_VM_EXEC_HISTORY=1 needs the fast engine (LAMBDA_VM_EXEC_ENGINE=fast \
                     or unset)"
                        .into(),
                ));
            }
            if walkers == 0 {
                return Err(Error::Prover(
                    "LAMBDA_VM_EXEC_HISTORY=1 needs walkers (LAMBDA_VM_BLOCK_WALKERS)".into(),
                ));
            }
            Ok((EngineKind::Fast, true))
        }
        None if engine == Some(EngineKind::Reference) || walkers == 0 => {
            Ok((engine.unwrap_or(EngineKind::Reference), false))
        }
        None => Ok((EngineKind::Fast, true)),
    }
}

/// `LAMBDA_VM_EXEC_HISTORY`'s value: `Some(true)` for `1`, `Some(false)` for
/// `0`, `None` when unset or empty ([`exec_mode`]'s default); anything else
/// is refused.
fn parse_exec_history(value: Option<&str>) -> Result<Option<bool>, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some("0") => Ok(Some(false)),
        Some("1") => Ok(Some(true)),
        Some(v) => Err(Error::Prover(format!(
            "LAMBDA_VM_EXEC_HISTORY={v}: 1 (the walkers read the executor's history), 0 (they \
             do not) or unset (the default: 1 on the fast engine with walkers)"
        ))),
    }
}

/// `LAMBDA_VM_WORD_STREAM`'s reading: unset, empty or `1` (the default), the
/// word memory format's word families are cut into chunks as the walk fills
/// them ([`WindowedTraceBuilder::stream_word_tables`]); `0`, the finish builds
/// them. The tables are the same. Anything else refuses the prove.
fn parse_word_stream(value: Option<&str>) -> Result<bool, Error> {
    match value.map(str::trim) {
        None | Some("" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(Error::Prover(format!(
            "LAMBDA_VM_WORD_STREAM={v}: 1 (the default: cut into chunks as the walk fills them) \
             or 0 (the finish builds the word families)"
        ))),
    }
}

/// How the streamed word families' chunks leave the walk
/// (`LAMBDA_VM_WORD_CHUNKS`). The chunks, and so the tables and the proof, are
/// the same under every one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WordChunks {
    /// `copy`: every window's rows appended to one list a
    /// family, each chunk copied out of its front.
    Copy,
    /// `part` (the default where supported): the windows' lists kept as they
    /// are, each chunk handed out as the parts its rows lie in
    /// ([`WindowedTraceBuilder::word_chunks_in_place`]).
    Parts,
}

/// `LAMBDA_VM_WORD_CHUNKS`'s reading: unset or empty selects the default for
/// the run, `copy` and `part` explicitly select a mode. Anything else
/// refuses the prove.
fn parse_word_chunks(value: Option<&str>) -> Result<Option<WordChunks>, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some("copy") => Ok(Some(WordChunks::Copy)),
        Some("part") => Ok(Some(WordChunks::Parts)),
        Some(v) => Err(Error::Prover(format!(
            "LAMBDA_VM_WORD_CHUNKS={v}: copy (each chunk copied out of one list a family) or \
             part (the default where supported: each chunk handed out as the windows' parts its \
             rows lie in)"
        ))),
    }
}

/// Default to handing out parts where the word families stream and their ops
/// are dropped as handed out. An explicit request for parts requires both.
fn resolve_word_chunks(
    chunks: Option<WordChunks>,
    word_stream: bool,
    drop_streamed_ops: bool,
) -> Result<WordChunks, Error> {
    match (chunks, word_stream && drop_streamed_ops) {
        (None | Some(WordChunks::Parts), true) => Ok(WordChunks::Parts),
        (None, false) | (Some(WordChunks::Copy), _) => Ok(WordChunks::Copy),
        (Some(WordChunks::Parts), false) => Err(Error::Prover(format!(
            "LAMBDA_VM_WORD_CHUNKS=part needs the word families streamed (the word memory \
             format and LAMBDA_VM_WORD_STREAM on: {word_stream}) and the streamed ops dropped as \
             handed out ({drop_streamed_ops})"
        ))),
    }
}

/// `LAMBDA_VM_LIGHT_WALK`: the walkers' light walk
/// ([`WindowedTraceBuilder::light_walk`]). Unset, empty or `2` (the default):
/// record mode's cycles that are no ECALL walked without their cells, each
/// load or store from its access record, and each window routed by its
/// walker; `1`: the cells skipped, the accumulator routing; `0`: the walk
/// before it (the rollback). The tables are the same at every level. Anything
/// else refuses the prove.
fn parse_light_walk(value: Option<&str>) -> Result<u8, Error> {
    match value.map(str::trim) {
        None | Some("" | "2") => Ok(2),
        Some("0") => Ok(0),
        Some("1") => Ok(1),
        Some(v) => Err(Error::Prover(format!(
            "LAMBDA_VM_LIGHT_WALK={v}: 2 (the default: record mode's cycles walked without their \
             cells, each window routed by its walker), 1 (the cells skipped only) or 0 (the walk \
             before it)"
        ))),
    }
}

/// `LAMBDA_VM_EXEC_HISTORY_CHECK=N`: in record mode, a check thread runs
/// today's lean pass over every window (its own timestamps and registers,
/// from the logs) and re-walks every `N`-th window as today's walkers do, from
/// the pass's entries and the executor's memory at the window's start; the
/// history's starting registers, first cells and the walkers' lists must
/// agree with it. Unset, empty or `0`: no check thread. Anything else refuses
/// the prove.
pub(crate) fn exec_history_check() -> Result<usize, Error> {
    parse_exec_history_check(cluster::tcp::setting("LAMBDA_VM_EXEC_HISTORY_CHECK").as_deref())
}

/// [`exec_history_check`]'s reading of its variable.
fn parse_exec_history_check(value: Option<&str>) -> Result<usize, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(0),
        Some(v) => v.parse().map_err(|_| {
            Error::Prover(format!(
                "LAMBDA_VM_EXEC_HISTORY_CHECK={v}: a window count (0: no re-walk)"
            ))
        }),
    }
}

/// The executor's stream: `full`, it writes each window's logs and its
/// per-cycle history; `lean`, only the access records, the ECALLs' cells and
/// each window's starting cells, and each walker re-runs its window from
/// them, rebuilding the logs byte for byte ([`executor::vm::fast::Replay`]).
/// Unset or empty, the default: lean wherever it runs, full elsewhere
/// ([`refuse_lean_stream`]); `full` turns it off; `lean` asks for it and is
/// refused where it does not run. The tables and the proof are the same.
pub const EXEC_STREAM_ENV: &str = "LAMBDA_VM_EXEC_STREAM";

/// [`EXEC_STREAM_ENV`]'s reading: `None` unset or empty (the default, lean
/// where it runs), `Some(false)` for `full`, `Some(true)` for `lean`.
/// Anything else refuses the prove.
fn parse_exec_stream(value: Option<&str>) -> Result<Option<bool>, Error> {
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some("full") => Ok(Some(false)),
        Some("lean") => Ok(Some(true)),
        Some(v) => Err(Error::Prover(format!(
            "{EXEC_STREAM_ENV}={v}: full (the executor writes the logs) or lean (the walkers \
             re-run each window from its access records); unset, lean where it runs"
        ))),
    }
}

/// The executor's stream asked for (`asked`, [`parse_exec_stream`]'s
/// reading) against whether the lean stream runs here (`fits`,
/// [`refuse_lean_stream`]): `lean` refused where it does not run, `full`
/// full, unset lean where it runs and full elsewhere.
fn resolve_exec_stream(asked: Option<bool>, fits: Result<(), Error>) -> Result<bool, Error> {
    match asked {
        Some(true) => fits.map(|()| true),
        Some(false) => Ok(false),
        None => Ok(fits.is_ok()),
    }
}

/// Refuses the lean stream ([`EXEC_STREAM_ENV`]) where it does not run: it
/// needs record mode (the fast engine's history, read by walkers) under the
/// word memory format, the light walk (a cycle's record found by counting),
/// and neither the sampled re-execution nor the history check (both read the
/// executor's logs). Never silently another mode.
fn refuse_lean_stream(
    history: bool,
    light_walk: u8,
    shadow: bool,
    history_check: usize,
) -> Result<(), Error> {
    let why = if !history {
        "record mode (LAMBDA_VM_EXEC_HISTORY on the fast engine, with walkers)"
    } else if light_walk == 0 {
        "the light walk (LAMBDA_VM_LIGHT_WALK 1 or 2)"
    } else if shadow {
        "no sampled re-execution (LAMBDA_VM_EXEC_SHADOW off): it reads the executor's logs"
    } else if history_check > 0 {
        "no history check (LAMBDA_VM_EXEC_HISTORY_CHECK 0): it re-walks the executor's logs"
    } else {
        return Ok(());
    };
    Err(Error::Prover(format!("{EXEC_STREAM_ENV}=lean needs {why}")))
}

/// The streamed build's executor thread, its own work apart from its waits
/// ([`BlockStamps::executor`]); with `send` ([`ProducerStamps::executor_send`])
/// they add up to the thread's span. A measurement; it changes nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExecutorStamps {
    /// When the thread started, since the streamed prove started.
    pub started: f64,
    /// The executor's setup: the program and the private input loaded.
    pub setup: f64,
    /// Executing, the logs written as it goes.
    pub run: f64,
    /// Handing each window out: its logs moved out as they lie
    /// ([`Executor::resume_owned`](executor::vm::execution::Executor::resume_owned))
    /// and the memory snapshot at the next window's start.
    pub handoff: f64,
    /// The windows handed out.
    pub windows: usize,
    /// Whether the executor wrote into buffers from the page-locked pool
    /// ([`POOL_EXEC_LOGS_ENV`] on, the pool locked, the fast engine).
    pub logs_pooled: bool,
    /// The windows whose logs lay in the pool, and their buffers' bytes; and
    /// those that lay in pageable memory.
    pub pooled_windows: usize,
    pub pooled_bytes: u64,
    pub pageable_windows: usize,
    pub pageable_bytes: u64,
    /// The executor thread's page faults and CPU seconds over its windows
    /// (`getrusage(RUSAGE_THREAD)`; Linux only).
    pub usage: Option<ThreadUsage>,
    /// The pad probe's dead bytes a cycle and the seconds writing them
    /// (`LAMBDA_VM_EXEC_PAD_PROBE`'s executor part; `None` when 0).
    pub pad: Option<(usize, f64)>,
    /// The lean stream ([`EXEC_STREAM_ENV`]): the executor wrote no logs, its
    /// walkers re-ran its windows.
    pub lean: bool,
    /// The cycles run, and the bytes the executor wrote for them: logs and
    /// history (the lists' lengths).
    pub cycles: u64,
    pub log_bytes: u64,
    pub history_bytes: u64,
}

/// A thread's page faults and CPU seconds, as `getrusage(RUSAGE_THREAD)`
/// counts them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThreadUsage {
    pub minor_faults: u64,
    pub major_faults: u64,
    pub system: f64,
    pub user: f64,
}

impl ThreadUsage {
    /// The calling thread's counts so far; `None` off Linux or on a failed call.
    #[cfg(target_os = "linux")]
    pub fn now() -> Option<Self> {
        let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `ru` is a valid, zeroed `rusage` the call fills.
        if unsafe { libc::getrusage(libc::RUSAGE_THREAD, ru.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: filled by the successful call above (and zeroed before it).
        let ru = unsafe { ru.assume_init() };
        let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        Some(Self {
            minor_faults: u64::try_from(ru.ru_minflt).unwrap_or(0),
            major_faults: u64::try_from(ru.ru_majflt).unwrap_or(0),
            system: secs(ru.ru_stime),
            user: secs(ru.ru_utime),
        })
    }

    /// The calling thread's counts so far; `None` off Linux.
    #[cfg(not(target_os = "linux"))]
    pub fn now() -> Option<Self> {
        None
    }

    /// What was counted from `before` to `self`.
    pub fn since(self, before: Self) -> Self {
        Self {
            minor_faults: self.minor_faults.saturating_sub(before.minor_faults),
            major_faults: self.major_faults.saturating_sub(before.major_faults),
            system: self.system - before.system,
            user: self.user - before.user,
        }
    }
}

impl ExecutorStamps {
    /// Counts a handed-out window's buffer as pooled or pageable.
    fn note_logs(&mut self, logs: &[executor::vm::logs::Log], capacity: usize) {
        let bytes =
            (capacity.max(logs.len()) * std::mem::size_of::<executor::vm::logs::Log>()) as u64;
        if multilinear::pinned::is_pinned(logs.as_ptr().cast(), bytes as usize) {
            self.pooled_windows += 1;
            self.pooled_bytes += bytes;
        } else {
            self.pageable_windows += 1;
            self.pageable_bytes += bytes;
        }
    }

    /// The `BLOCK EXECUTOR LOG BUFFERS:` line.
    fn log_buffers_line(&self) -> String {
        format!(
            "BLOCK EXECUTOR LOG BUFFERS: from the pool {} ({}) · {} windows in the pool, {:.3} GB · {} pageable, {:.3} GB\n",
            if self.logs_pooled { "on" } else { "off" },
            POOL_EXEC_LOGS_ENV,
            self.pooled_windows,
            self.pooled_bytes as f64 / 1e9,
            self.pageable_windows,
            self.pageable_bytes as f64 / 1e9,
        )
    }

    /// The `BLOCK EXECUTOR STREAM:` line: the stream and the bytes the
    /// executor wrote, in all and a cycle.
    fn stream_line(&self) -> String {
        let written = self.log_bytes + self.history_bytes;
        format!(
            "BLOCK EXECUTOR STREAM: {} ({EXEC_STREAM_ENV}) · {} cycles · written: logs {:.3} GB, history {:.3} GB · {:.2} bytes a cycle\n",
            if self.lean { "lean" } else { "full" },
            self.cycles,
            self.log_bytes as f64 / 1e9,
            self.history_bytes as f64 / 1e9,
            written as f64 / self.cycles.max(1) as f64,
        )
    }

    /// The `BLOCK EXECUTOR:` line, `send` the thread's blocked sends.
    fn line(&self, send: f64) -> String {
        format!(
            "BLOCK EXECUTOR: started at {:.2}s · setup {:.2}s · execute {:.2}s · hand-off {:.2}s ({} windows, logs moved) · send-blocked {:.2}s · own {:.2}s\n",
            self.started,
            self.setup,
            self.run,
            self.handoff,
            self.windows,
            send,
            self.setup + self.run + self.handoff,
        )
        .replace(
            '\n',
            &(self
                .usage
                .map(|u| {
                    format!(
                        " · faults minor {} major {} · system {:.2}s · user {:.2}s",
                        u.minor_faults, u.major_faults, u.system, u.user
                    )
                })
                .unwrap_or_default()
                + &self
                    .pad
                    .map(|(bytes, secs)| {
                        format!(" · pad probe {bytes} bytes a cycle in {secs:.2}s")
                    })
                    .unwrap_or_default()
                + "\n"),
        )
    }
}

/// [`ProducerStamps`] as the threads add to them, in nanoseconds.
#[derive(Default)]
struct ProducerWaits {
    executor_send: std::sync::atomic::AtomicU64,
    walker_recv: std::sync::atomic::AtomicU64,
    walker_send: std::sync::atomic::AtomicU64,
    accumulator_recv: std::sync::atomic::AtomicU64,
    accumulator_send: std::sync::atomic::AtomicU64,
    layout_send: std::sync::atomic::AtomicU64,
    worker_permit: std::sync::atomic::AtomicU64,
    worker_recv: std::sync::atomic::AtomicU64,
}

impl ProducerWaits {
    /// Adds the time since `since` to `wait`.
    fn add(wait: &std::sync::atomic::AtomicU64, since: Instant) {
        Self::add_duration(wait, since.elapsed());
    }

    fn add_duration(wait: &std::sync::atomic::AtomicU64, duration: std::time::Duration) {
        let nanos = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        wait.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
    }

    fn stamps(&self) -> ProducerStamps {
        let s = |wait: &std::sync::atomic::AtomicU64| {
            wait.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
        };
        ProducerStamps {
            executor_send: s(&self.executor_send),
            walker_recv: s(&self.walker_recv),
            walker_send: s(&self.walker_send),
            accumulator_recv: s(&self.accumulator_recv),
            accumulator_send: s(&self.accumulator_send),
            layout_send: s(&self.layout_send),
            worker_permit: s(&self.worker_permit),
            worker_recv: s(&self.worker_recv),
        }
    }
}

impl BlockStamps {
    /// One line a group and a total, `BLOCK …` prefixed, for a box log.
    pub fn report(&self) -> String {
        self.report_with_device_trims(None)
    }

    pub(crate) fn report_with_device_trims(&self, device_trims: Option<u64>) -> String {
        let sum = |f: fn(&GroupStamps) -> f64| self.groups.iter().map(f).sum::<f64>();
        let polys: usize = self.groups.iter().map(|g| g.polys).sum();
        let tree: usize = self.groups.iter().map(|g| g.tree_bytes).sum();
        let mut out = format!(
            "BLOCK SHAPE: tables {} · groups {} · chains {} · cells {:.3} G · tree tops {:.2} GiB\n",
            self.tables,
            self.groups.len(),
            polys,
            self.cells as f64 / 1e9,
            tree as f64 / (1u64 << 30) as f64,
        );
        for (g, s) in self.groups.iter().enumerate() {
            out.push_str(&format!(
                "BLOCK GROUP {g}: tables {} · polys {} · cells {:.1} M || A wait {:.3} upload {:.3} paid {:.3} commit {:.3} retire {:.3} from@{:.2} done@{:.2} || B upload {:.3} argue {:.3} encode {:.3} open {:.3}{}\n",
                s.tables,
                s.polys,
                s.cells as f64 / 1e6,
                s.wait_a,
                s.upload_a,
                s.upload_paid,
                s.commit,
                s.retire,
                s.committed_at - s.commit - s.retire - s.ood,
                s.committed_at,
                s.upload_b,
                s.argue,
                s.encode,
                s.open,
                // Under the overlap: what of the openings phase B waited for.
                if self.phase_b_overlap {
                    format!(" paid {:.3}", s.open_paid)
                } else {
                    String::new()
                },
            ));
        }
        // Phase A's commit-time out-of-domain answers: how many, where their
        // columns were evaluated, and what they cost the committer.
        let ood_max = self.groups.iter().map(|g| g.ood).fold(0.0, f64::max);
        out.push_str(&format!(
            "BLOCK COMMIT OOD: answers {} · columns on card {} · on host {} · seconds {:.3} (max group {:.3})\n",
            polys,
            self.groups.iter().map(|g| g.ood_counts.on_card).sum::<usize>(),
            self.groups.iter().map(|g| g.ood_counts.on_host).sum::<usize>(),
            sum(|g| g.ood),
            ood_max,
        ));
        if !self.build_marks.is_empty() {
            let marks: Vec<String> = self
                .build_marks
                .iter()
                .map(|(label, at)| format!("{label} {at:.2}"))
                .collect();
            out.push_str(&format!("BLOCK BUILD MARKS: {}\n", marks.join(" · ")));
        }
        if self.streamed.1 > 0 || self.streamed.0 > 0.0 {
            out.push_str(&format!(
                "BLOCK STREAM: windows collected at {:.2}s · run built at {:.2}s · {} chunks streamed · layout busy {:.2}s · phase A ended at {:.2}s (all since the streamed prove started, execution included)\n",
                self.streamed.0, self.build, self.streamed.1, self.prep, self.phase_a,
            ));
            out.push_str(&format!(
                "BLOCK WINDOWS: {} windows · walk {:.2}s (walker thread) · route+append {:.2}s · chunk handout {:.2}s (accumulator thread) · finish {:.2}s\n",
                self.windows.windows,
                self.windows.walk,
                self.windows.route,
                self.windows.generate,
                self.build - self.streamed.0,
            ));
            let p = &self.producer;
            out.push_str(&format!(
                "BLOCK PRODUCER: executor send-blocked {:.2}s · walker recv-wait {:.2}s send-blocked {:.2}s · accumulator recv-wait {:.2}s send-blocked {:.2}s · layout hand-on blocked {:.2}s · workers permit-wait {:.2}s recv-wait {:.2}s (summed)\n",
                p.executor_send,
                p.walker_recv,
                p.walker_send,
                p.accumulator_recv,
                p.accumulator_send,
                p.layout_send,
                p.worker_permit,
                p.worker_recv,
            ));
            if self.executor.windows > 0 {
                out.push_str(&self.executor.line(p.executor_send));
                out.push_str(&self.executor.log_buffers_line());
                out.push_str(&self.executor.stream_line());
            }
            let h = &self.windows.handout;
            let tables: Vec<String> = StreamTable::ALL
                .iter()
                .filter(|t| h.chunks[t.position()] > 0)
                .map(|&t| {
                    let i = t.position();
                    format!(
                        "{} {:.2} · {:.2} · {} · {:.1} M",
                        stream_base(t),
                        h.take[i],
                        h.count[i],
                        h.chunks[i],
                        h.copied[i] as f64 / 1e6,
                    )
                })
                .collect();
            out.push_str(&format!(
                "BLOCK HANDOUT: take {:.2}s · count {:.2}s · copied {:.1} M ops || per table (take s · count s · chunks · copied ops): {}\n",
                h.take.iter().sum::<f64>(),
                h.count.iter().sum::<f64>(),
                h.copied.iter().sum::<usize>() as f64 / 1e6,
                tables.join(" | "),
            ));
            out.push_str(&match &self.windows.count_thread {
                Some(c) => {
                    let tables: Vec<String> = StreamTable::ALL
                        .iter()
                        .filter(|t| c.chunks[t.position()] > 0)
                        .map(|&t| {
                            let i = t.position();
                            format!("{} {:.2} · {}", stream_base(t), c.busy[i], c.chunks[i])
                        })
                        .collect();
                    format!(
                        "BLOCK HANDOUT COUNT: on a thread of its own · busy {:.2}s · waited for chunks {:.2}s · the windows' end waited {:.2}s for its last chunks and {:.3}s to add its counts || per table (busy s · chunks): {}\n",
                        c.busy.iter().sum::<f64>(),
                        c.idle,
                        c.drain,
                        c.merge,
                        tables.join(" | "),
                    )
                }
                None => "BLOCK HANDOUT COUNT: on the accumulator's thread (the count above)\n"
                    .to_string(),
            });
            let l = &self.layout;
            let marks: Vec<String> = l
                .marks
                .iter()
                .map(|(label, at)| format!("{label} {at:.2}"))
                .collect();
            let closed: Vec<String> = l.closed_at.iter().map(|at| format!("{at:.2}")).collect();
            out.push_str(&format!(
                "BLOCK LAYOUT: {} worker(s), at most {} chunk(s) unpacked · {} · groups closed at [{}] · packer waited on phase A {:.2}s · chunks laid out {:.2}s (summed)\n",
                l.workers,
                if l.ahead_most == 0 && l.workers > 0 {
                    "unbounded".to_string()
                } else {
                    l.ahead_most.to_string()
                },
                marks.join(" · "),
                closed.join(", "),
                l.blocked,
                l.chunks,
            ));
            let slowest: Vec<String> = l
                .slowest
                .iter()
                .map(|(name, secs)| format!("{name} {secs:.3}"))
                .collect();
            out.push_str(&format!(
                "BLOCK REST LAYOUT: slowest tables (s) {}\n",
                slowest.join(" · ")
            ));
            out.push_str(&format!(
                "BLOCK REST PACKED: {} tables laid out narrow from the finish, {:.2} GiB\n",
                l.packed_rest.0,
                l.packed_rest.1 as f64 / (1u64 << 30) as f64,
            ));
            let c = &self.windows.card_fill;
            let ((widens, widen_s), (fills, fill_s)) = self.upload_times;
            out.push_str(&format!(
                "BLOCK CARD FILL: KECCAK_RND {} tables held as their records, {:.2} MiB · filled \
                 from records on the card {} · on the host {} · CPU chunks {} as records, {} \
                 filled on the host · streamed records {:.2} GiB · room ran out at {} · CPU logs out of step {} · \
                 card upload (timed) packed {widens} tables {widen_s:.3} s, records {fills} \
                 tables {fill_s:.3} s · SHIFT chunks {} as records, {} filled on the host\n",
                l.records_rest.0,
                l.records_rest.1 as f64 / (1u64 << 20) as f64,
                self.records_fills.0,
                self.records_fills.1,
                c.cpu[0],
                c.cpu[1],
                c.records_bytes as f64 / (1u64 << 30) as f64,
                c.room_out
                    .map_or("never".to_string(), |(table, index)| format!(
                        "{table:?}[{index}]"
                    )),
                c.out_of_step,
                c.shift[0],
                c.shift[1],
            ));
            let released = self.groups.iter().filter(|g| g.records_released > 0);
            let mut pages = multilinear::records::PagesReturned::default();
            for g in &self.groups {
                pages += g.records_pages;
            }
            out.push_str(&format!(
                "BLOCK CARD FILL released: records let go in phase B after their groups' \
                 openings {:.3} GiB · {} groups · pages handed back to the OS {:.3} GiB of {} \
                 buffers ({} shared, {} refused) in {:.2} s on a thread of their own\n",
                released.clone().map(|g| g.records_released).sum::<usize>() as f64
                    / (1u64 << 30) as f64,
                released.count(),
                pages.bytes as f64 / (1u64 << 30) as f64,
                pages.buffers,
                pages.shared,
                pages.failed,
                self.groups
                    .iter()
                    .map(|g| g.records_return_secs)
                    .sum::<f64>(),
            ));
            let (on, [direct, narrowed, again, wide]) = l.gpack;
            out.push_str(&format!(
                "BLOCK GPACK: G-pack {}: {direct} written packed, {narrowed} narrowed after, {again} \
                 written again, {wide} built wide then packed\n",
                if on { "on" } else { "off" },
            ));
            let tables: Vec<String> = l
                .rest_tables
                .iter()
                .map(|(name, at, group)| format!("{name}@{at:.2}·g{group}"))
                .collect();
            out.push_str(&format!(
                "BLOCK REST TABLES (laid out at · group): {}\n",
                tables.join(" ")
            ));
        }
        let ((card_calls, card_secs), (host_calls, host_secs)) = self.top_routes;
        out.push_str(&format!(
            "BLOCK RECOMMIT: 0 (a revived commitment builds no tree) · first-round paths from kept tops: {} calls · {} leaves re-hashed · on the card {card_calls} calls in {card_secs:.3} s · on the host (fallback) {host_calls} calls in {host_secs:.3} s · dropped {} · phase B on one thread + one upload helper{}\n",
            self.top_paths.0,
            self.top_paths.1,
            self.drop_levels
                .map_or("-".to_string(), |d| d.to_string()),
            if self.phase_b_overlap {
                " + one opening helper"
            } else {
                ""
            },
        ));
        if host_calls > 0 {
            out.push_str(&format!(
                "BLOCK WARN: {host_calls} first-round path calls of codewords on the card were re-hashed on the host (the fallback; LAMBDA_VM_TOP_PATHS_HOST or a failed card re-hash): {host_secs:.2} s\n"
            ));
        }
        let reserved: Vec<String> = self
            .groups
            .iter()
            .map(|g| format!("{}", g.argue_reserved >> 20))
            .collect();
        out.push_str(&format!(
            "BLOCK ARGUE HW: max {} MiB · per group [{}] (the ledger's peak through each argue, the next group's upload included)\n",
            self.groups
                .iter()
                .map(|g| g.argue_reserved >> 20)
                .max()
                .unwrap_or(0),
            reserved.join(", "),
        ));
        // Phase B's ledger, for an overlap of group g's openings with group
        // g + 1's argue: what the two would hold at once, against the budget.
        let mib = |b: u64| b >> 20;
        let per_group: Vec<String> = self
            .groups
            .iter()
            .map(|g| {
                format!(
                    "{}/{}/{}/{}",
                    mib(g.argue_base),
                    mib(g.argue_reserved),
                    mib(g.open_room),
                    mib(g.open_reserved)
                )
            })
            .collect();
        // Under the overlap the two ran at once: each transition's own window
        // (in group order of the argue), measured.
        let overlap: Vec<String> = if self.phase_b_overlap {
            self.groups
                .iter()
                .filter(|g| g.transition_reserved > 0)
                .map(|g| format!("{}", mib(g.transition_reserved)))
                .collect()
        } else {
            self.groups
                .windows(2)
                .map(|w| {
                    let both =
                        w[0].open_reserved + w[1].argue_reserved.saturating_sub(w[1].argue_base);
                    format!("{}", mib(both))
                })
                .collect()
        };
        out.push_str(&format!(
            "BLOCK PHASE-B LEDGER: budget {} MiB · per group base/argue/room/open [{}] MiB · open(g) beside argue(g+1) [{}] MiB{} · revive room refusals {} · turn refusals {} · GKR tree refusals {} · openings on the host {} · round-0 openings re-encoded on the host {} ({} stacks, {:.2} s)\n",
            mib(multilinear::gpu::reserve_budget()),
            per_group.join(", "),
            overlap.join(", "),
            if self.phase_b_overlap { " measured" } else { "" },
            multilinear::gpu::room_revive_refusals(),
            multilinear::gpu::room_turn_refusals(),
            multilinear::gpu::gkr_tree_refusals(),
            multilinear::gpu::open_host_fallbacks(),
            multilinear::gpu::open_host_reencodes().0,
            multilinear::gpu::open_host_reencodes().1,
            multilinear::gpu::open_host_reencodes().2,
        ));
        out.push_str(&self.overlap_line(device_trims));
        if self.phase_b_sched {
            out.push_str(&self.sched_line());
        }
        // Phase A's ledger and its upload: what each group's upload took, what
        // the committer paid of it, and what the commit promised beside it.
        let hidden = sum(|g| g.upload_a - g.upload_paid);
        let uploaded = sum(|g| g.upload_a);
        let per_group: Vec<String> = self
            .groups
            .iter()
            .map(|g| format!("{}/{}", mib(g.commit_base), mib(g.commit_reserved)))
            .collect();
        out.push_str(&format!(
            "BLOCK PHASE-A LEDGER: budget {} MiB · per group base/peak [{}] MiB · upload {:.3}s, paid {:.3}s, hidden {:.3}s ({:.0} %) · stores refused beside a commit {} · commit room refusals {}\n",
            mib(multilinear::gpu::reserve_budget()),
            per_group.join(", "),
            uploaded,
            sum(|g| g.upload_paid),
            hidden,
            if uploaded > 0.0 { 100.0 * hidden / uploaded } else { 0.0 },
            self.groups.iter().filter(|g| g.ahead_refused).count(),
            multilinear::gpu::room_commit_refusals(),
        ));
        // The real card beside phase A's ledger: what the memory pool held
        // before and after each group's commit (it keeps freed blocks, so the
        // values only rise; a commit's growth is what it, and what ran beside
        // it, took from the card beyond what the pool already held).
        let pool: Vec<String> = self
            .groups
            .iter()
            .map(|g| format!("{}/{}", mib(g.commit_pool_before), mib(g.commit_pool_after)))
            .collect();
        out.push_str(&format!(
            "BLOCK PHASE-A POOL: per group reserved before/after its commit [{}] MiB\n",
            pool.join(", "),
        ));
        out.push_str(&multilinear_block::cs_probe_lines(&self.groups));
        out.push_str(&multilinear_block::zc_lane_lines(&self.groups));
        out.push_str(&multilinear_block::local_lane_lines(&self.groups));
        out.push_str(&multilinear_block::merge_probe_lines(&self.groups));
        if let Some(p) = self.pinned {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            out.push_str(&format!(
                "BLOCK PINNED POOL: on · {:.2} GiB, {:.2} locked in {:.3}s before the prove · handed out {:.2} GiB, then {:.2} GiB pageable once spent · phase A's uploads {:.2} of {:.2} GiB from the pool ({:.0} %) · at most {:.2} GiB allocated and not yet uploaded · held at phase A's end {} · lists gave back {:.2} GiB of tails in {} shrinks ({} moved out) · asked {:.2} of {:.2} GiB given ({:.1} %)\n",
                gib(p.pool_bytes),
                gib(p.locked_bytes),
                p.lock_seconds,
                gib(p.carved_bytes),
                gib(p.spilled_bytes),
                gib(p.upload_pinned),
                gib(p.upload_bytes),
                if p.upload_bytes > 0 { 100.0 * p.upload_pinned as f64 / p.upload_bytes as f64 } else { 0.0 },
                gib(p.pending_most),
                p.held_bytes
                    .map_or("unread".to_string(), |b| format!("{:.2} GiB", gib(b))),
                gib(p.shrunk_bytes),
                p.shrinks,
                p.shrink_moved,
                gib(p.requested_bytes),
                gib(p.usable_bytes),
                if p.usable_bytes > 0 { 100.0 * p.requested_bytes as f64 / p.usable_bytes as f64 } else { 0.0 },
            ));
        } else {
            out.push_str("BLOCK PINNED POOL: off\n");
        }
        if !self.open_split.is_empty() {
            let parts: Vec<String> = self
                .open_split
                .iter()
                .map(|(name, v)| format!("{name} {v:.3}"))
                .collect();
            out.push_str(&format!(
                "BLOCK OPEN SPLIT (host s on the prover's thread): {}\n",
                parts.join(" · ")
            ));
        }
        let argue = sum(|g| g.argue);
        let open = sum(|g| g.open);
        let tax = sum(|g| g.upload_b + g.encode);
        out.push_str(&format!(
            "BLOCK PREPARED: tables {} · derived in {:.3}\n",
            self.prepared.0, self.prepared.1
        ));
        let packed_cells: usize = self.groups.iter().map(|g| g.packed_cells).sum();
        let packed_bytes: usize = self.groups.iter().map(|g| g.packed_bytes).sum();
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        out.push_str(&format!(
            "BLOCK NARROW: {:?} · tables packed {} of {} · cells {:.3} of {:.3} G · {:.2} → {:.2} GiB ({:.2} B/cell) · pack waited {:.3}s, busy {:.3}s (phase A) · host widens {} tables, {:.3} G cells\n",
            self.narrow,
            self.groups.iter().map(|g| g.packed_tables).sum::<usize>(),
            self.tables,
            packed_cells as f64 / 1e9,
            self.cells as f64 / 1e9,
            gib(packed_cells * 8),
            gib(packed_bytes),
            if packed_cells == 0 {
                0.0
            } else {
                packed_bytes as f64 / packed_cells as f64
            },
            sum(|g| g.pack),
            sum(|g| g.pack_busy),
            self.host_widens.0,
            self.host_widens.1 as f64 / 1e9,
        ));
        if let Some((start, end)) = self.phase_b_unix {
            let spans: Vec<String> = self
                .phase_b_order
                .iter()
                .filter_map(|&g| {
                    self.groups
                        .get(g)
                        .map(|s| format!("{g}@{:.3}-{:.3}", s.start_b, s.end_b))
                })
                .collect();
            out.push_str(&format!(
                "BLOCK PHASE-B SPAN: unix {start:.3} to {end:.3} · groups in phase B's order (group@start-end, seconds into phase B): {}\n",
                spans.join(" ")
            ));
        }
        out.push_str(&format!(
            "BLOCK PHASES: execute {:.2} · build {:.2} · prep {:.2} · A {:.2} (wait {:.2} upload {:.2} paid {:.2} commit {:.2} retire {:.2}) · B {:.2} (argue {:.2} open {:.2} tax {:.2} = upload {:.2} + encode {:.2})\n",
            self.execute,
            self.build,
            self.prep,
            self.phase_a,
            sum(|g| g.wait_a),
            sum(|g| g.upload_a),
            sum(|g| g.upload_paid),
            sum(|g| g.commit),
            sum(|g| g.retire),
            self.phase_b,
            argue,
            open,
            tax,
            sum(|g| g.upload_b),
            sum(|g| g.encode),
        ));
        if let Some(drops) = &self.drops {
            out.push_str(&format!("BLOCK DROPS: {drops}\n"));
        }
        out
    }

    /// Phase B's overlap ([`BlockOptions::phase_b_overlap`]), on or off: the
    /// transitions whose openings ran beside the next argue and those that ran
    /// alone after a refusal; the openings' seconds beside an argue, how many
    /// of them the driver still waited for (paid) and the rest (hidden), and
    /// the seconds of the openings run alone; the argues' seconds; the largest
    /// transition's ledger peak; the openings' stream draws by pool, beside an
    /// argue (whose foreground count holds the argue's draws too) and alone
    /// (theirs only); the card's drain-and-trims. Off, every opening runs
    /// alone.
    /// Phase B's driver thread over its group turns
    /// ([`GroupStamps::sched_b`]): its CPU time and run-queue delay in all and
    /// by tenth of phase B (a turn counted in the tenth it started in), and
    /// the first three tenths', when the regenerators are busiest; or why
    /// there is nothing to print. A delay that rises where the card idles
    /// says the thread was runnable and not running: CPU contention.
    fn sched_line(&self) -> String {
        let turns: Vec<(f64, u64, u64)> = self
            .groups
            .iter()
            .filter_map(|g| g.sched_b.map(|(cpu, wait)| (g.start_b, cpu, wait)))
            .collect();
        if turns.is_empty() {
            return "BLOCK PHASE-B SCHED: unavailable (/proc/thread-self/schedstat did not read)\n"
                .to_string();
        }
        if turns.iter().all(|&(_, cpu, wait)| cpu == 0 && wait == 0) {
            return "BLOCK PHASE-B SCHED: unavailable (schedstat reads zeros: the kernel keeps no \
                    scheduler statistics)\n"
                .to_string();
        }
        let ns = 1e-9;
        let mut cpu = [0.0f64; 10];
        let mut wait = [0.0f64; 10];
        for &(start, c, w) in &turns {
            let tenth = if self.phase_b > 0.0 {
                ((start / self.phase_b * 10.0) as usize).min(9)
            } else {
                0
            };
            cpu[tenth] += c as f64 * ns;
            wait[tenth] += w as f64 * ns;
        }
        let list = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:.2}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "BLOCK PHASE-B SCHED: the driver thread over {} group turns · CPU {:.3} s · run-queue delay \
             {:.3} s · first three tenths of phase B: CPU {:.3} s, run-queue delay {:.3} s · by tenth \
             (a turn in the tenth it began) CPU [{}] · run-queue delay [{}]\n",
            turns.len(),
            cpu.iter().sum::<f64>(),
            wait.iter().sum::<f64>(),
            cpu[..3].iter().sum::<f64>(),
            wait[..3].iter().sum::<f64>(),
            list(&cpu),
            list(&wait),
        )
    }

    fn overlap_line(&self, device_trims: Option<u64>) -> String {
        let beside = || self.groups.iter().filter(|g| g.overlapped);
        let alone = || self.groups.iter().filter(|g| !g.overlapped);
        // Summed from +0.0: an empty f64 sum is -0.0, which prints a sign.
        let sum = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0, |a, b| a + b);
        let opened = sum(&mut beside().map(|g| g.encode + g.open));
        let paid = sum(&mut beside().map(|g| g.open_paid));
        let draws = |groups: &mut dyn Iterator<Item = &GroupStamps>| {
            groups.fold((0u64, 0u64), |(f, b), g| {
                (f + g.open_draws.0, b + g.open_draws.1)
            })
        };
        let (beside_f, beside_b) = draws(&mut beside());
        let (alone_f, alone_b) = draws(&mut alone());
        let peak = self
            .groups
            .iter()
            .map(|g| g.transition_reserved)
            .max()
            .unwrap_or(0);
        format!(
            "BLOCK PHASE-B OVERLAP: {} · transitions overlapped {} of {} (serial after a refusal {}) · openings beside an argue {opened:.3} s, hidden {:.3} s, paid {paid:.3} s + alone {:.3} s · argue {:.3} s · transition ledger peak max {} MiB (budget {} MiB) · openings' stream draws beside an argue background {beside_b} / foreground {beside_f} (the argue's too), alone background {alone_b} / foreground {alone_f} · trims {}{}\n",
            match (self.phase_b_overlap, self.phase_b_pinned) {
                (_, true) => "pinned",
                (true, false) => "on",
                (false, false) => "off",
            },
            beside().count(),
            self.groups.len().saturating_sub(1),
            self.groups
                .iter()
                .filter(|g| g.serial_after_refusal)
                .count(),
            opened - paid,
            sum(&mut alone().map(|g| g.open_paid)),
            self.groups.iter().map(|g| g.argue).sum::<f64>(),
            peak >> 20,
            multilinear::gpu::reserve_budget() >> 20,
            device_trims.unwrap_or_else(multilinear::gpu::device_trims),
            if self.phase_b_overlap {
                let (pinned, pageable, bytes) = self.background_readbacks;
                format!(
                    " · the openings' read-backs pinned {pinned} / pageable {pageable} ({:.1} MiB pinned)",
                    bytes as f64 / (1u64 << 20) as f64
                )
            } else {
                String::new()
            },
        )
    }
}

/// The CPU tables' heights a block statement states, at the CPU tables'
/// positions (`crate::cpu_proof_start`), each at most [`BLOCK_CPU_MAX_VARS`]
/// variables. [`BlockAirInputs::new`] then checks them against the clock.
pub(crate) fn block_cpu_heights(
    counts: &TableCounts,
    table_num_vars: &[u8],
) -> Result<Vec<usize>, Error> {
    let start = crate::cpu_proof_start(true, counts);
    let stated = start
        .checked_add(counts.cpu)
        .and_then(|end| table_num_vars.get(start..end))
        .ok_or_else(|| {
            Error::InvalidTableCounts("the statement states fewer heights than CPU tables".into())
        })?;
    stated
        .iter()
        .enumerate()
        .map(|(k, &vars)| {
            if usize::from(vars) > BLOCK_CPU_MAX_VARS {
                return Err(Error::InvalidTableCounts(format!(
                    "CPU[{k}] states 2^{vars} rows — a block takes at most 2^{BLOCK_CPU_MAX_VARS}"
                )));
            }
            Ok(1usize << vars)
        })
        .collect()
}

/// The counts a block statement may declare: [`TableCounts::validate`], with
/// COPY, KECCAK, KECCAK_RND and ECDAS chunked (at most [`BLOCK_MAX_COPY`],
/// [`BLOCK_MAX_KECCAK`], [`BLOCK_MAX_KECCAK_RND`] and [`BLOCK_MAX_ECDAS`]
/// tables) and ECREC at most [`BLOCK_MAX_ECREC`] tables, one a range. The
/// retired chips' counts (ECSM, HINT, BLAKE3, IS_WH) stay at one table here
/// and are refused when nonzero ([`chip_tables`]).
pub fn validate_block_counts(counts: &TableCounts) -> Result<(), Error> {
    for (name, count, max) in [
        ("copy", counts.copy, BLOCK_MAX_COPY),
        ("keccak", counts.keccak, BLOCK_MAX_KECCAK),
        ("keccak_rnd", counts.keccak_rnd, BLOCK_MAX_KECCAK_RND),
        ("ecdas", counts.ecdas, BLOCK_MAX_ECDAS),
        ("ecrec", counts.ecrec, BLOCK_MAX_ECREC),
    ] {
        if count > max {
            return Err(Error::InvalidTableCounts(format!(
                "{name} count is {count} — a block takes at most {max}"
            )));
        }
    }
    let mut rest = counts.clone();
    rest.copy = rest.copy.min(1);
    rest.keccak = rest.keccak.min(1);
    rest.keccak_rnd = rest.keccak_rnd.min(1);
    rest.ecdas = rest.ecdas.min(1);
    rest.ecrec = rest.ecrec.min(1);
    rest.validate()
}

/// The proof-order index range of each chunked table, with its height cap in
/// variables. The order is [`VmAirs::air_refs`]'s: the [`FIXED_TABLE_COUNT`]
/// fixed tables, then COPY, KECCAK, KECCAK_RND, ECDAS, … (pinned
/// against the AIR names by `chunked_table_ranges_name_the_chunked_airs`).
/// Counts whose total passed [`TableCounts::total`] cannot overflow these sums.
/// The retired chips' counts are zero here ([`chip_tables`] refuses any other
/// first), so they place no table.
pub(crate) fn chunked_table_ranges(
    counts: &TableCounts,
) -> [(&'static str, std::ops::Range<usize>, usize); 4] {
    let copy = FIXED_TABLE_COUNT;
    let keccak = copy + counts.copy;
    let keccak_rnd = keccak + counts.keccak;
    let ecdas = keccak_rnd + counts.keccak_rnd;
    [
        ("COPY", copy..keccak, BLOCK_COPY_MAX_VARS),
        ("KECCAK", keccak..keccak_rnd, BLOCK_KECCAK_MAX_VARS),
        ("KECCAK_RND", keccak_rnd..ecdas, BLOCK_KECCAK_RND_MAX_VARS),
        ("ECDAS", ecdas..ecdas + counts.ecdas, BLOCK_ECDAS_MAX_VARS),
    ]
}

/// Every table at most [`BLOCK_MAX_TABLE_VARS`] variables, so no group's chain
/// is taller than the larger of the format's stack and 2^27.
pub(crate) fn check_table_heights(table_num_vars: &[u8]) -> Result<(), Error> {
    if let Some((idx, &num_vars)) = table_num_vars
        .iter()
        .enumerate()
        .find(|&(_, &n)| usize::from(n) > BLOCK_MAX_TABLE_VARS)
    {
        return Err(Error::InvalidTableCounts(format!(
            "table {idx} states 2^{num_vars} rows — a block table takes at most \
             2^{BLOCK_MAX_TABLE_VARS}"
        )));
    }
    Ok(())
}

/// BITWISE's position in a block's tables: the first fixed table
/// ([`crate::VmAirs::air_refs`]'s order).
pub(crate) const BITWISE_TABLE: usize = 0;

/// BITWISE's stated height, held to its fixed 2^20 rows
/// ([`NUM_VARS`](crate::tables::bitwise::NUM_VARS)), the only height its
/// preprocessed columns have. Refused by name here rather
/// than left to the preprocessed check's dimension mismatch further on: the
/// WHIR query count is derived from the statement's tallest stack, and
/// BITWISE's (21 columns of 2^20 rows, 25 variables) is what holds it at the
/// production count for every block, so the pin is a rule of its own.
pub(crate) fn check_bitwise_height(table_num_vars: &[u8]) -> Result<(), Error> {
    match table_num_vars.get(BITWISE_TABLE) {
        Some(&n) if usize::from(n) == crate::tables::bitwise::NUM_VARS => Ok(()),
        stated => Err(Error::InvalidTableCounts(format!(
            "BITWISE states {} — its table is 2^{} rows",
            stated.map_or("no height".to_string(), |n| format!("2^{n} rows")),
            crate::tables::bitwise::NUM_VARS
        ))),
    }
}

/// Every chunked table under its cap, against the statement's heights: COPY
/// at most [`BLOCK_COPY_MAX_VARS`] variables, KECCAK
/// [`BLOCK_KECCAK_MAX_VARS`], KECCAK_RND [`BLOCK_KECCAK_RND_MAX_VARS`] and
/// ECDAS [`BLOCK_ECDAS_MAX_VARS`]. Run once the heights are known to be one per
/// table, after [`chip_tables`].
pub(crate) fn check_chunked_heights(
    counts: &TableCounts,
    table_num_vars: &[u8],
) -> Result<(), Error> {
    for (name, range, max_vars) in chunked_table_ranges(counts) {
        for (k, idx) in range.enumerate() {
            let num_vars = usize::from(table_num_vars[idx]);
            if num_vars > max_vars {
                return Err(Error::InvalidTableCounts(format!(
                    "{name}[{k}] (table {idx}) states 2^{num_vars} rows — a block takes at most \
                     2^{max_vars}"
                )));
            }
        }
    }
    Ok(())
}

/// MEMW_R's slot holds the residual register tables, whose
/// rows the verifier caps ([`crate::tables::register_residual::MAX_ROWS_TOTAL`]): a
/// keep-alive has no requester, so without the cap a statement could state
/// enough of them to carry a register's clock past the field.
/// `residual_num_vars` are the residual tables' heights in variables, as the statement
/// states them.
pub(crate) fn check_residual_rows(
    residual_num_vars: impl IntoIterator<Item = u8>,
) -> Result<(), Error> {
    let rows: u128 = residual_num_vars
        .into_iter()
        .map(|num_vars| 1u128 << num_vars.min(127))
        .sum();
    if rows > u128::from(crate::tables::register_residual::MAX_ROWS_TOTAL) {
        return Err(Error::InvalidTableCounts(format!(
            "the residual register table states {rows} rows — a block takes at most {}",
            crate::tables::register_residual::MAX_ROWS_TOTAL
        )));
    }
    Ok(())
}

/// The word the statement of a block absorbs right after the table counts:
/// the word memory format named in the transcript.
pub(crate) const WORD_MEMORY_WORD: u64 = u64::from_le_bytes(*b"MEMWORDS");

/// The word memory format's table families, in [`VmAirs::air_refs`] order
/// and [`BlockWhirProof::word_memory`]'s
/// ([`crate::tables::word_cpu::WORD_TABLES`], defined where a build without
/// the block prover sees it too).
pub use crate::tables::word_cpu::WORD_TABLES;

/// What a block's statement absorbs right after the table counts:
/// [`WORD_MEMORY_WORD`] and each word family's count (`words`,
/// [`BlockWhirProof::word_memory`]), then the call tables (`calls`,
/// [`BlockWhirProof::call_tables`]: [`crate::call_tables::statement_words`],
/// two words when there are none).
pub(crate) fn fused_statement_words(words: [u64; 7], calls: &[[u64; 2]]) -> Vec<u64> {
    #[cfg(test)]
    if STATEMENT_BEFORE_CALL_TABLES.with(std::cell::Cell::get) {
        return std::iter::once(WORD_MEMORY_WORD).chain(words).collect();
    }
    std::iter::once(WORD_MEMORY_WORD)
        .chain(words)
        .chain(crate::call_tables::statement_words(calls))
        .collect()
}

/// The word tables a block states: each family's count.
pub(crate) fn stated_word_counts(stated: [u64; 7]) -> Result<[usize; 7], Error> {
    let mut counts = [0usize; 7];
    for (count, &n) in counts.iter_mut().zip(&stated) {
        *count = usize::try_from(n).map_err(|_| {
            Error::InvalidTableCounts(format!("{n} word tables do not fit a usize"))
        })?;
    }
    Ok(counts)
}

/// Refuses any but `[0, 0]` retired fused memory tables (MEM_LOAD,
/// MEM_STORE): the pair is absorbed nowhere, so no value of it may ride in a
/// proof.
pub fn fused_tables(stated: [u64; 2]) -> Result<(), Error> {
    if stated == [0, 0] {
        return Ok(());
    }
    Err(Error::InvalidTableCounts(format!(
        "the word memory format states no fused table, not {stated:?}"
    )))
}

/// The tables the word memory format retires, by name: their counts in a
/// statement.
fn retired_counts(counts: &TableCounts) -> [(&'static str, u64); 4] {
    [
        ("LOAD", counts.load as u64),
        ("STORE", counts.store as u64),
        ("MEMW", counts.memw as u64),
        ("MEMW_A", counts.memw_aligned as u64),
    ]
}

/// Refuses a statement that states any table the word memory format retires:
/// LOAD, STORE, MEMW, MEMW_A. Their byte tokens would be a second memory
/// beside the words, which nothing ties to it.
pub(crate) fn retired_tables(counts: &TableCounts) -> Result<(), Error> {
    #[cfg(test)]
    if RETIRED_COUNTS_UNCHECKED.with(std::cell::Cell::get) {
        return Ok(());
    }
    match retired_counts(counts).into_iter().find(|&(_, n)| n != 0) {
        Some((table, n)) => Err(Error::InvalidTableCounts(format!(
            "the word memory format states no {table} table, not {n}"
        ))),
        None => Ok(()),
    }
}

/// The tables of the retired chips, by name: the accelerators' counts in a
/// statement but COPY's (COPY_W's under the word format), KECCAK's
/// (KECCAK_W's: keccak256 alone) and its round chip's, ECREC's (ECREC_W's)
/// and ECDAS's (no memory: ECREC's chains), whose word messages MEMW_W
/// takes. No AIR of a retired chip is left; the statement keeps their counts
/// as it always has.
fn chip_counts(counts: &TableCounts, _words: [u64; 7]) -> [(&'static str, u64); 4] {
    // Every count named, so a table added to the counts is placed here before
    // the verifier builds: refused below, or one of the format's.
    let TableCounts {
        // The CPU's, the ALU's and MEMW_R's: no memory messages of their own.
        cpu: _,
        lt: _,
        mul: _,
        dvrm: _,
        shift: _,
        branch: _,
        memw_register: _,
        eq: _,
        bytewise: _,
        cpu32: _,
        // Retired under the word format (`retired_counts`).
        memw: _,
        memw_aligned: _,
        load: _,
        store: _,
        // The chips the word format takes.
        copy: _,
        keccak: _,
        keccak_rnd: _,
        ecrec: _,
        ecdas: _,
        // The retired chips.
        is_wh,
        blake3,
        ecsm,
        hint,
    } = counts;
    [
        ("IS_WH", *is_wh as u64),
        ("BLAKE3", *blake3 as u64),
        ("ECSM", *ecsm as u64),
        ("HINT", *hint as u64),
    ]
}

/// Refuses a statement that states a table of a retired chip: IS_WH, BLAKE3,
/// ECSM, HINT. No AIR of them is left and the executor refuses their calls;
/// the verifier refuses their counts by name before it places any table
/// from the counts. COPY's tables (COPY_W's), KECCAK's (KECCAK_W's) and its round
/// chip's, ECREC's (ECREC_W's) and ECDAS's, and MEMW_W's, which takes their
/// word messages, are the format's.
pub(crate) fn chip_tables(counts: &TableCounts, words: [u64; 7]) -> Result<(), Error> {
    #[cfg(test)]
    if CHIP_COUNTS_UNCHECKED.with(std::cell::Cell::get) {
        return Ok(());
    }
    match chip_counts(counts, words)
        .into_iter()
        .find(|&(_, n)| n != 0)
    {
        Some((table, n)) => Err(Error::InvalidTableCounts(format!(
            "the word memory format takes no {table} call yet: no {table} table, not {n}"
        ))),
        None => Ok(()),
    }
}

/// Every PAGE_W table at its one height, [`crate::tables::page_w::NUM_VARS`]
/// variables, by name: a taller one would mint the next page's words a second
/// time. `tables` pairs each table's name with its stated height.
pub(crate) fn check_page_w_heights<'a>(
    tables: impl IntoIterator<Item = (&'a str, u8)>,
) -> Result<(), Error> {
    match tables.into_iter().find(|(name, num_vars)| {
        name.starts_with(crate::tables::page_w::NAME_PREFIX)
            && usize::from(*num_vars) != crate::tables::page_w::NUM_VARS
    }) {
        Some((name, num_vars)) => Err(Error::InvalidTableCounts(format!(
            "{name} states 2^{num_vars} rows — a PAGE_W table is 2^{}",
            crate::tables::page_w::NUM_VARS
        ))),
        None => Ok(()),
    }
}

/// Every page table at its place, under its name and at its height, each
/// derived by the verifier from its page tables `pages`
/// ([`block_page_tables`]): the tables `first..first + pages.len()` of `tables`
/// (each table's name and stated height, in AIR order) are the page tables in
/// their order, each named [`PageTable::name`](crate::tables::page_w::PageTable::name)
/// and stated at exactly its
/// [`num_vars`](crate::tables::page_w::PageTable::num_vars). A page table
/// stated a row taller would mint the next page's first word a second time; a
/// block's name is its class, base and pages, so a statement can present no
/// block the verifier did not cut.
pub(crate) fn check_page_table_heights<'a>(
    pages: &[crate::tables::page_w::PageTable],
    first: usize,
    tables: impl IntoIterator<Item = (&'a str, u8)>,
) -> Result<(), Error> {
    let stated: Vec<(&str, u8)> = tables.into_iter().skip(first).take(pages.len()).collect();
    if stated.len() != pages.len() {
        return Err(Error::InvalidTableCounts(format!(
            "{} page tables from table {first}, the statement states {}",
            pages.len(),
            stated.len()
        )));
    }
    for (page, (name, num_vars)) in pages.iter().zip(stated) {
        if name != page.name() {
            return Err(Error::InvalidTableCounts(format!(
                "page table {} is {name}",
                page.name()
            )));
        }
        if usize::from(num_vars) != page.num_vars() {
            return Err(Error::InvalidTableCounts(format!(
                "{name} states 2^{num_vars} rows — its {} pages are 2^{}",
                page.pages(),
                page.num_vars()
            )));
        }
    }
    Ok(())
}

/// Every word table (a [`WORD_TABLES`] family's) at most
/// [`BLOCK_WORD_MAX_VARS`] variables, by name. `tables` pairs each table's name
/// with its stated height.
pub(crate) fn check_word_heights<'a>(
    tables: impl IntoIterator<Item = (&'a str, u8)>,
) -> Result<(), Error> {
    match tables.into_iter().find(|(name, num_vars)| {
        name.split_once('[')
            .is_some_and(|(family, _)| WORD_TABLES.contains(&family))
            && usize::from(*num_vars) > BLOCK_WORD_MAX_VARS
    }) {
        Some((name, num_vars)) => Err(Error::InvalidTableCounts(format!(
            "{name} states 2^{num_vars} rows — a block takes at most 2^{BLOCK_WORD_MAX_VARS}"
        ))),
        None => Ok(()),
    }
}

/// Every call table (a stated kind's, `calls` as the verifier read them) at
/// most its kind's cap in variables
/// ([`crate::call_tables::CallCaps::max_vars`]), by name, and each stated
/// kind named by exactly as many tables as it states: a kind's table that
/// is not named `<NAME>[i]` is refused, never left out of its cap. `tables`
/// pairs each table's name with its stated height.
pub(crate) fn check_call_heights<'a>(
    calls: &[(crate::call_tables::CallTable, usize)],
    tables: impl IntoIterator<Item = (&'a str, u8)>,
) -> Result<(), Error> {
    let mut named = vec![0usize; calls.len()];
    for (name, num_vars) in tables {
        let Some((family, _)) = name.split_once('[') else {
            continue;
        };
        let Some(at) = calls.iter().position(|(kind, _)| kind.name() == family) else {
            continue;
        };
        named[at] += 1;
        let kind = calls[at].0;
        let max_vars = crate::call_tables::caps_of(kind).map_or(0, |caps| caps.max_vars);
        if usize::from(num_vars) > max_vars {
            return Err(Error::InvalidTableCounts(format!(
                "{name} states 2^{num_vars} rows — a block takes at most 2^{max_vars}"
            )));
        }
    }
    for (&(kind, stated), &n) in calls.iter().zip(&named) {
        if n != stated {
            return Err(Error::InvalidTableCounts(format!(
                "{name} tables: {stated} stated, {n} in the layout named {name}[i]",
                name = kind.name()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, the word format takes any chip's table
    /// ([`chip_tables`]' refusal taken out, a control mutant).
    pub(crate) static CHIP_COUNTS_UNCHECKED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Test only: on this thread, the word format takes the tables it retires
    /// ([`retired_tables`]' refusal taken out, a control mutant).
    pub(crate) static RETIRED_COUNTS_UNCHECKED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Test only: on this thread, every page with initial data is settled by
    /// the prepared opening ([`prepared_tables`]' dense arm), on the prover's
    /// side and the verifier's alike, so a test reaches that arm with a
    /// program far below the density threshold.
    pub(crate) static DENSE_PAGES_FORCED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// The most rows a word table may state, in variables: the block's chunk of
/// every streamed family (`MaxRowsConfig::uniform(1 << 21)`).
pub const BLOCK_WORD_MAX_VARS: usize = 21;

/// The block statement: the monolithic multilinear one under
/// [`MULTILINEAR_BLOCK_TAG`] (`more_counts` after its table counts:
/// [`fused_statement_words`]), then the group partition — the count, then per
/// group its size and its tables' indices, every value a little-endian `u64`
/// (so the roots that follow stay on a field-element boundary).
#[allow(clippy::too_many_arguments)]
pub(crate) fn absorb_block(
    t: &mut impl IsTranscript<E>,
    tag: &[u8],
    elf_bytes: &[u8],
    public_output: &[u8],
    table_counts: &TableCounts,
    more_counts: &[u64],
    num_private_input_pages: usize,
    runtime_page_ranges: &[RuntimePageRange],
    table_num_vars: &[u8],
    config: &multilinear::whir_chain::ChainConfig,
    groups: &[Vec<u32>],
    split: Option<&slot_plan::Split>,
) {
    absorb_block_with_digest(
        t,
        tag,
        &statement::elf_digest(elf_bytes),
        public_output,
        table_counts,
        more_counts,
        num_private_input_pages,
        runtime_page_ranges,
        table_num_vars,
        config,
        groups,
        split,
    );
}

#[allow(clippy::too_many_arguments)]
fn absorb_block_with_digest(
    t: &mut impl IsTranscript<E>,
    tag: &[u8],
    elf_digest: &multilinear::whir_commit::Commitment,
    public_output: &[u8],
    table_counts: &TableCounts,
    more_counts: &[u64],
    num_private_input_pages: usize,
    runtime_page_ranges: &[RuntimePageRange],
    table_num_vars: &[u8],
    config: &multilinear::whir_chain::ChainConfig,
    groups: &[Vec<u32>],
    split: Option<&slot_plan::Split>,
) {
    absorb_tagged(
        t,
        tag,
        "block",
        elf_digest,
        public_output,
        table_counts,
        more_counts,
        num_private_input_pages,
        runtime_page_ranges,
        table_num_vars,
        config,
    );
    t.append_bytes(&(groups.len() as u64).to_le_bytes());
    for group in groups {
        t.append_bytes(&(group.len() as u64).to_le_bytes());
        for &index in group {
            t.append_bytes(&u64::from(index).to_le_bytes());
        }
    }
    // Route 2 pair: the split record, after the groups, only when present (one machine absorbs
    // nothing new).
    if let Some(split) = split {
        t.append_bytes(PAIR_SPLIT_LABEL);
        t.append_bytes(&pair_split_word(split));
    }
}

/// The domain word before a pair statement's split record in the statement's absorb, 32 bytes: the
/// statement's bytes stay a multiple of 8 (route 2's front seed reads them in 8-byte words).
const PAIR_SPLIT_LABEL: &[u8; 32] = b"lambda-vm route2 pair split v1\0\0";

/// A split record as the statement absorbs it: its five bytes and three zero bytes (one 8-byte
/// word, the statement's alignment).
fn pair_split_word(split: &slot_plan::Split) -> [u8; 8] {
    let mut word = [0u8; 8];
    word[..split.len()].copy_from_slice(split);
    word
}

/// A partition of `tables` tables into non-empty groups: every index below
/// `tables`, each exactly once. Returns the indices in proof order.
pub fn validate_groups(groups: &[Vec<u32>], tables: usize) -> Result<Vec<usize>, Error> {
    let mut seen = vec![false; tables];
    let mut order = Vec::with_capacity(tables);
    for group in groups {
        if group.is_empty() {
            return Err(Error::InvalidTableCounts("an empty group".to_string()));
        }
        for &index in group {
            let index = index as usize;
            match seen.get_mut(index) {
                Some(slot) if !*slot => *slot = true,
                Some(_) => {
                    return Err(Error::InvalidTableCounts(format!(
                        "table {index} is in two groups"
                    )));
                }
                None => {
                    return Err(Error::InvalidTableCounts(format!(
                        "group names table {index} of {tables}"
                    )));
                }
            }
            order.push(index);
        }
    }
    if order.len() != tables {
        return Err(Error::InvalidTableCounts(format!(
            "the groups cover {} of {tables} tables",
            order.len()
        )));
    }
    Ok(order)
}

/// A table cut into tables of `rows` rows each, in row order. Every VM table's
/// constraints read one row (no shifted reads), so each piece is a table of
/// the same AIR, and the bus sums over the pieces are the sum over the whole.
pub(crate) fn split_rows(table: TraceTable<F, E>, rows: usize) -> Vec<TraceTable<F, E>> {
    let pieces = table.main_table.height / rows.max(1);
    first_pieces(table, rows, pieces)
}

/// [`split_rows`] for a family the block cuts at a fixed number of rows
/// (KECCAK_RND, KECCAK, ECDAS), keeping as many pieces as `padding`
/// counts ([`CutPadding::tables`]) of the table's real rows: its rows up to the
/// last one whose `mu` (the family's multiplicity column, zero on a padding
/// row) is set. Under [`CutPadding::LastTable`] the pieces of padding rows
/// alone go, as the finish leaves them unbuilt; under [`CutPadding::WholeRun`]
/// every piece stays.
fn split_cut(
    table: TraceTable<F, E>,
    rows: usize,
    mu: usize,
    padding: CutPadding,
) -> Vec<TraceTable<F, E>> {
    let height = table.main_table.height;
    match padding {
        CutPadding::LastTable if height > rows => {
            let real = (0..height)
                .rev()
                .find(|&row| *table.main_table.get(row, mu) != FieldElement::zero())
                .map_or(0, |row| row + 1);
            let pieces = padding.tables(real, rows).clamp(1, height / rows);
            first_pieces(table, rows, pieces)
        }
        _ => split_rows(table, rows),
    }
}

/// The first `pieces` of [`split_rows`]'s tables; `table` itself when it is no
/// taller than `rows`.
fn first_pieces(table: TraceTable<F, E>, rows: usize, pieces: usize) -> Vec<TraceTable<F, E>> {
    let height = table.main_table.height;
    if height <= rows {
        return vec![table];
    }
    let step = table.step_size;
    let width = table.main_table.width;
    // Row-major in, row-major out: each piece is a run of whole rows, copied
    // as they lie (a transposition of KECCAK_RND's 1,480 columns is what this
    // used to cost).
    (0..pieces.min(height / rows))
        .into_par_iter()
        .map(|k| {
            let mut data = Vec::with_capacity(rows * width);
            for row in k * rows..(k + 1) * rows {
                data.extend_from_slice(table.main_table.get_row(row));
            }
            TraceTable::new_main(data, width, step)
        })
        .collect()
}

/// One table of the proof: its layout and its columns, taken out of the trace
/// (whose row-major copy goes when `release_rows`), checked against the
/// columns the program implies.
fn table_of<'a>(
    air: &'a dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
    trace: &mut TraceTable<F, E>,
    shape: (usize, usize),
    release_rows: bool,
) -> Result<CommittedTable<'a, F, E>, Error> {
    table_of_checked(air, trace, shape, release_rows, true)
}

/// [`table_of`], its preprocessed-column check `check`ed or not (a test's
/// `Deviations::unchecked_preprocessed`).
fn table_of_checked<'a>(
    air: &'a dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
    trace: &mut TraceTable<F, E>,
    (width, num_vars): (usize, usize),
    release_rows: bool,
    check: bool,
) -> Result<CommittedTable<'a, F, E>, Error> {
    let layout = layout_of(air, width, num_vars)
        .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))?;
    let mut columns = trace.main_table.columns_blocked();
    // The row-major copy goes as soon as the columns exist: a block's traces
    // are tens of GiB, and two copies of them at once is the peak this entry
    // point exists to avoid.
    if release_rows {
        trace.main_table = Table::new(Vec::new(), 0);
    }
    for (col, expected) in air.precomputed_columns().iter().enumerate() {
        if check && columns.get(col) != Some(expected) {
            return Err(Error::Prover(format!(
                "{}: preprocessed column {col} is not what the program implies",
                air.name(),
            )));
        }
    }
    CommittedTable::from_layout(layout, |col| core::mem::take(&mut columns[col as usize]))
        .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))
}

/// The CPU tables' heights of a rest the finish built after a streamed walk. A
/// CPU chunk the walk streamed is still a placeholder here, with no rows; its
/// height is the streamed chunk's, `cpu_rows` (a streamed CPU chunk is always
/// full, `MaxRowsConfig::cpu` rows), the height [`StreamAirs`] lays it out with.
/// The finish puts the placeholders first; one after a built table is refused.
fn rest_cpu_heights(traces: &Traces, cpu_rows: usize) -> Result<Vec<usize>, Error> {
    let streamed = traces.cpus.iter().take_while(|t| t.num_rows() == 0).count();
    if traces.cpus[streamed..].iter().any(|t| t.num_rows() == 0) {
        return Err(Error::Prover(
            "a streamed CPU chunk's placeholder after a built CPU table".to_string(),
        ));
    }
    Ok(traces
        .cpus
        .iter()
        .enumerate()
        .map(|(k, t)| if k < streamed { cpu_rows } else { t.num_rows() })
        .collect())
}

/// [`table_of`] for a trace the finish packed as it built it
/// ([`BlockOptions::pack_finished`]): its packed columns become the table's,
/// held narrow from the start, with no column of field elements made; the
/// preprocessed columns are checked word for word against the program's.
pub(crate) fn table_of_narrow<'a>(
    air: &'a dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
    trace: &mut TraceTable<F, E>,
    (width, num_vars): (usize, usize),
) -> Result<CommittedTable<'a, F, E>, Error> {
    let layout = layout_of(air, width, num_vars)
        .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))?;
    let packed = trace
        .take_narrow_main()
        .ok_or_else(|| Error::Prover(format!("{}: no packed columns", air.name())))?;
    trace.main_table = Table::new(Vec::new(), 0);
    if packed.cols() != width || packed.rows() != 1usize << num_vars {
        return Err(Error::Prover(format!(
            "{}: packed {} × {}, the table is {width} × 2^{num_vars}",
            air.name(),
            packed.cols(),
            packed.rows()
        )));
    }
    for (col, expected) in air.precomputed_columns().iter().enumerate() {
        let same = col < packed.cols()
            && packed
                .column(col)
                .iter()
                .eq(expected.iter().map(|value| value.value()));
        if !same {
            return Err(Error::Prover(format!(
                "{}: preprocessed column {col} is not what the program implies",
                air.name(),
            )));
        }
    }
    CommittedTable::from_narrow(layout, packed)
        .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))
}

/// [`table_of_narrow`] for a trace held as the records its rows come from (a
/// finish's KECCAK_RND table, [`WindowedTraceBuilder::card_fill_keccak_rnd`];
/// a streamed CPU or MEMW_R chunk,
/// [`WindowedTraceBuilder::card_fill_streamed`]): its records become the
/// table's, and the card fills its columns from them as its group uploads it.
/// A table whose AIR's preprocessed columns are not the leading columns its
/// records fill from the row index alone is refused
/// (`multilinear::records::TableRecords::row_index_columns`).
pub(crate) fn table_of_records<'a>(
    air: &'a dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
    trace: &mut TraceTable<F, E>,
    (width, num_vars): (usize, usize),
) -> Result<CommittedTable<'a, F, E>, Error> {
    let layout = layout_of(air, width, num_vars)
        .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))?;
    let records = trace
        .take_records_main()
        .ok_or_else(|| Error::Prover(format!("{}: no records", air.name())))?;
    trace.main_table = Table::new(Vec::new(), 0);
    if records.cols() != width || records.rows() != 1usize << num_vars {
        return Err(Error::Prover(format!(
            "{}: records of {} × {}, the table is {width} × 2^{num_vars}",
            air.name(),
            records.cols(),
            records.rows()
        )));
    }
    // The AIR's preprocessed columns must be the ones the fill writes from the
    // row index alone: the check of them reads the columns, which only the
    // fill makes, so a count the records do not declare is refused.
    let preprocessed = if air.is_preprocessed() {
        air.num_precomputed_columns()
    } else {
        0
    };
    if preprocessed != records.row_index_columns() {
        return Err(Error::Prover(format!(
            "{}: {preprocessed} preprocessed columns, its records fill {} from the row index",
            air.name(),
            records.row_index_columns(),
        )));
    }
    CommittedTable::from_records(layout, records)
        .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))
}

/// A prepared table's index in [`VmAirs::air_refs`] order and the columns its
/// opening settles.
pub(crate) type PreparedColumns = (usize, Vec<Vec<FieldElement<F>>>);

/// The prepared tables' columns' bytes, at their capacities.
fn prepared_bytes(prepared: &[PreparedColumns]) -> usize {
    prepared
        .iter()
        .flat_map(|(_, columns)| columns)
        .map(crate::tables::trace_builder::vec_heap_bytes)
        .sum()
}

/// One group's PREPARED commitment ([`multilinear_block::BlockPrepared`]): the
/// leading preprocessed columns of the group's prepared tables, stacked in the
/// group's order and committed under the block's parameters. Both sides derive
/// it from the program and the partition — the prover opens it, the verifier
/// absorbs its roots and checks the opening — and no proof carries it.
pub(crate) struct GroupPrepared {
    pub(crate) group: usize,
    /// `(position in the proof's table order, prefix length)`, in stack order.
    pub(crate) tables: Vec<(usize, usize)>,
    pub(crate) columns: Vec<Mle<F>>,
    pub(crate) roots: Vec<multilinear::whir_commit::Commitment>,
    pub(crate) commitment: multilinear::stacked_eval::StackedCommitment<F>,
}

/// A prepared stack committed from a store sent narrow ([`GroupStack::commit`]):
/// the columns' packed bytes, and whether the commit read them from the card
/// (`sent`; `false` when the plan or the card kept them on the host), with the
/// upload's seconds.
pub(crate) struct NarrowCommit {
    pub(crate) store: multilinear::gpu::PackedStore,
    pub(crate) words: u64,
    pub(crate) sent: bool,
    pub(crate) upload_secs: f64,
    /// The bytes were packed ahead, in the level's host part
    /// ([`GroupStack::pack_narrow`]), not on the commit's path.
    pub(crate) packed_ahead: bool,
}

/// What a narrow commit keeps free on the card beside its store and its own
/// promises.
const NARROW_COMMIT_MARGIN_BYTES: u64 = 1 << 30;

/// One group's prepared stack before its commitment: which tables, and their
/// prefixes' columns concatenated in the group's order.
#[derive(Clone)]
pub(crate) struct GroupStack {
    pub(crate) group: usize,
    /// `(position in the proof's table order, AIR index, prefix length)`.
    pub(crate) tables: Vec<(usize, usize, usize)>,
    pub(crate) columns: std::sync::Arc<Vec<Mle<F>>>,
    /// The columns packed narrow ahead of the commit (in the level's host
    /// part, beside the base's phase B), for [`Self::commit`] to send
    /// without packing them on its path; `None` packs there.
    pub(crate) packed: Option<multilinear::gpu::PackedStore>,
    /// Optional resident cache of the prepared tree tops, which hold no card memory.
    pub(crate) retired: Option<
        std::sync::Arc<
            std::sync::OnceLock<std::sync::Arc<multilinear::stacked_eval::RetiredStack<F>>>,
        >,
    >,
}

impl GroupStack {
    /// [`Self::packed`] made now: the stack's columns packed narrow, on
    /// whatever pool the caller runs this on.
    pub(crate) fn pack_narrow(&mut self) {
        self.packed = multilinear::gpu::pack_store(&multilinear::stacking::borrow(&self.columns));
    }

    /// The positions and prefix lengths needed to open the stack.
    pub(crate) fn table_prefixes(&self) -> Vec<(usize, usize)> {
        self.tables
            .iter()
            .map(|&(position, _, n)| (position, n))
            .collect()
    }

    /// The stack's shapes, one `(columns, variables)` per table: what its layout
    /// is built from.
    pub(crate) fn shapes(&self) -> Vec<(usize, usize)> {
        let mut at = 0usize;
        self.tables
            .iter()
            .map(|&(_, _, n)| {
                let vars = self.columns[at].num_vars();
                at += n;
                (n, vars)
            })
            .collect()
    }
}

/// The groups' prepared stacks, in group order: each group's prepared tables
/// ([`prepared_tables`]) in the group's table order. A pure function of the
/// prepared set and the partition — what both sides commit.
pub(crate) fn group_stacks(
    prepared: Vec<PreparedColumns>,
    groups: &[Vec<u32>],
) -> Result<Vec<GroupStack>, Error> {
    group_prepared(prepared, groups)?
        .into_iter()
        .map(|group| group.into_stack(|_, columns| columns))
        .collect()
}

/// The prepared entries of one group in commitment order. Each entry records
/// its position in proof order and its AIR index.
pub(crate) struct PreparedGroup<T> {
    pub(crate) group: usize,
    pub(crate) tables: Vec<(usize, usize, T)>,
}

impl<T> PreparedGroup<T> {
    pub(crate) fn into_stack(
        self,
        columns_of: impl Fn(usize, T) -> Vec<Vec<FieldElement<F>>>,
    ) -> Result<GroupStack, Error> {
        let mut tables = Vec::with_capacity(self.tables.len());
        let mut columns = Vec::new();
        for (position, air, input) in self.tables {
            let table_columns = columns_of(air, input);
            tables.push((position, air, table_columns.len()));
            for column in table_columns {
                columns.push(prepared_column(self.group, column)?);
            }
        }
        Ok(GroupStack {
            group: self.group,
            tables,
            columns: std::sync::Arc::new(columns),
            packed: None,
            retired: None,
        })
    }
}

pub(crate) fn group_prepared<T>(
    prepared: Vec<(usize, T)>,
    groups: &[Vec<u32>],
) -> Result<Vec<PreparedGroup<T>>, Error> {
    let mut by_table = Vec::new();
    for (table, input) in prepared {
        if by_table.len() <= table {
            by_table.resize_with(table + 1, || None);
        }
        by_table[table] = Some(input);
    }
    let mut stacks = Vec::new();
    let mut position = 0usize;
    for (g, group) in groups.iter().enumerate() {
        let mut stack = PreparedGroup {
            group: g,
            tables: Vec::new(),
        };
        for &table in group {
            let table = table as usize;
            if let Some(input) = by_table.get_mut(table).and_then(Option::take) {
                stack.tables.push((position, table, input));
            }
            position += 1;
        }
        if !stack.tables.is_empty() {
            stacks.push(stack);
        }
    }
    if let Some(table) = by_table.iter().position(Option::is_some) {
        return Err(Error::Prover(format!(
            "prepared table {table} is in no group"
        )));
    }
    Ok(stacks)
}

fn prepared_column(group: usize, values: Vec<FieldElement<F>>) -> Result<Mle<F>, Error> {
    Mle::new(values).map_err(|e| Error::Prover(format!("group {group}: {e:?}")))
}

/// Where DECODE sits among a block's tables, found by NAME.
///
/// ⚠ Not a constant and not a position. The opening binds the pinned columns to
/// ONE table's reduced point, and a prover able to aim them at a different
/// table's point would be settling them against challenges they were never
/// bound to. So the index is asserted against the AIR that carries the columns,
/// and "exactly one" is part of the assertion: a table set with two DECODEs, or
/// none, is a layout nobody meant to build.
pub(crate) fn decode_table_index(
    airs: &[&dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>],
) -> Result<usize, Error> {
    let found: Vec<usize> = airs
        .iter()
        .enumerate()
        .filter(|(_, air)| air.name() == "DECODE")
        .map(|(i, _)| i)
        .collect();
    match found.as_slice() {
        [only] => Ok(*only),
        _ => Err(Error::Prover(format!(
            "a block's table set must carry exactly one DECODE, it carries {} (at {found:?})",
            found.len(),
        ))),
    }
}

/// Inputs to one prepared table's fixed columns. DECODE takes the stack's ELF;
/// a page takes its full config, which is borrowed until a root is kept.
#[derive(Clone, PartialEq, Eq)]
pub(crate) enum TableInput<'a> {
    Decode {
        prefix: usize,
    },
    Page {
        config: Cow<'a, crate::tables::page::PageConfig>,
        prefix: usize,
    },
}

impl TableInput<'_> {
    pub(crate) fn shape(&self, decode_num_vars: usize) -> (usize, usize) {
        match self {
            Self::Decode { prefix } => (*prefix, decode_num_vars),
            Self::Page { prefix, .. } => (*prefix, crate::tables::page_w::NUM_VARS),
        }
    }

    pub(crate) fn columns(&self, air: AirRef<'_>) -> Vec<Vec<FieldElement<F>>> {
        match self {
            Self::Decode { .. } => air.precomputed_columns(),
            Self::Page { config, .. } => crate::tables::page_w::preprocessed_columns(config),
        }
    }

    pub(crate) fn into_owned(self) -> TableInput<'static> {
        match self {
            Self::Decode { prefix } => TableInput::Decode { prefix },
            Self::Page { config, prefix } => TableInput::Page {
                config: Cow::Owned(config.into_owned()),
                prefix,
            },
        }
    }
}

/// The tables a block opens out of band, in [`VmAirs::air_refs`] order, with
/// the inputs to the columns each opening settles:
/// - DECODE: its ELF-derived columns, all of them;
/// - every genesis page the genesis rule stacks
///   ([`crate::genesis::genesis_stack_plan`]): its offset and four initial word columns.
///
/// These are the columns an in-guest verifier cannot evaluate: five columns of
/// 2^20, and a dense page whose sparse form is millions of rows. So the block
/// settles them with an opening, as an epoch settles DECODE. The result is a
/// function of the ELF and the page configs alone. The rule reads no private
/// page's bytes, so the prover's and the verifier's views of the configs give
/// the same set.
pub(crate) fn prepared_table_list<'a>(
    airs: &VmAirs,
    page_configs: &'a [crate::tables::page::PageConfig],
    format: &BlockFormat,
) -> Result<Vec<(usize, TableInput<'a>)>, Error> {
    if !format.prepared {
        return Ok(Vec::new());
    }
    let refs = airs.air_refs();
    // The page tables, cut as the AIR set's were: one a page but under the
    // word memory format's page runs.
    let page_tables = block_page_tables(page_configs, format)?;
    if page_tables.len() != airs.pages.len() {
        return Err(Error::Prover(format!(
            "{} page tables for {} page AIRs",
            page_tables.len(),
            airs.pages.len()
        )));
    }
    let first_page = first_page_index(airs)?;
    let decode = decode_table_index(&refs)?;
    let mut tables = vec![(
        decode,
        TableInput::Decode {
            prefix: refs[decode].num_precomputed_columns(),
        },
    )];
    let num_vars = crate::tables::page_w::NUM_VARS;
    // The rule reads the pages, never the tables: the page count it is
    // charged at and each page's candidacy are the same at any page run.
    let plan = crate::genesis::genesis_stack_plan(page_configs, num_vars);
    #[cfg(test)]
    let forced = DENSE_PAGES_FORCED.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let forced = false;
    for route in plan
        .routes
        .iter()
        .filter(|route| route.dense || (forced && route.has_init && route.nonzero > 0))
    {
        // A dense page has a nonzero byte: a page of data, a table of its own
        // at any page run.
        let page = route.table;
        let table = page_tables
            .iter()
            .position(|t| t.first == page && t.kind == crate::tables::page_w::PageTableKind::Page)
            .ok_or_else(|| {
                Error::Prover(format!(
                    "the dense page {:#x} is not a page table of its own",
                    route.page_base
                ))
            })?;
        tables.push((
            first_page + table,
            TableInput::Page {
                config: Cow::Borrowed(&page_configs[page]),
                prefix: crate::tables::page_w::NUM_PREPROCESSED_COLS,
            },
        ));
    }
    tables.sort_by_key(|&(table, _)| table);
    Ok(tables)
}

/// Materialize the listed prepared tables' columns for the prover and the
/// host base verifier.
pub(crate) fn prepared_tables(
    airs: &VmAirs,
    page_configs: &[crate::tables::page::PageConfig],
    format: &BlockFormat,
) -> Result<Vec<PreparedColumns>, Error> {
    let tables = prepared_table_list(airs, page_configs, format)?;
    if tables.is_empty() {
        return Ok(Vec::new());
    }
    let refs = airs.air_refs();
    Ok(tables
        .into_iter()
        .map(|(air, input)| (air, input.columns(refs[air])))
        .collect())
}

/// Whether the partition has a single prepared stack with exactly the canonical table order.
/// `canonical` contains the dense page indices in base order, then DECODE's index.
#[allow(dead_code)] // Used by the packing tests and reserved for keyed verification.
pub(crate) fn canonical_prepared(groups: &[Vec<u32>], canonical: &[u32]) -> bool {
    let tables: std::collections::HashSet<_> = canonical.iter().copied().collect();
    let mut stacks = groups.iter().filter_map(|group| {
        let mut prepared = group
            .iter()
            .copied()
            .filter(|id| tables.contains(id))
            .peekable();
        prepared.peek().is_some().then_some(prepared)
    });
    stacks
        .next()
        .is_some_and(|stack| stack.eq(canonical.iter().copied()))
        && stacks.next().is_none()
}

/// Where the page tables start in [`VmAirs::air_refs`] order (its length when
/// there are none): page `i` of the configs is table `first + i`.
/// The index is [`crate::family_start`] of the page family: the one sub-proof order (audit pin
/// N4-2), not a search of the built set.
pub(crate) fn first_page_index(airs: &VmAirs) -> Result<usize, Error> {
    if airs.pages.is_empty() {
        Ok(airs.air_refs().len())
    } else {
        Ok(airs.family_start(crate::AirFamily::Page))
    }
}

/// The page traces a build made, `pages` of them, against the AIR set's page
/// tables: one each, or the build cut its pages otherwise than the format.
pub(crate) fn check_page_traces(airs: &VmAirs, pages: usize) -> Result<(), Error> {
    if pages != airs.pages.len() {
        return Err(Error::Prover(format!(
            "the build made {pages} page tables, the format's AIR set holds {}",
            airs.pages.len()
        )));
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct PreparedCommitError {
    group: Option<usize>,
    pub(crate) source: multilinear::Error,
}

impl From<PreparedCommitError> for Error {
    fn from(err: PreparedCommitError) -> Self {
        let source = err.source;
        Error::Prover(match err.group {
            Some(group) => format!("group {group}: {source:?}"),
            None => format!("{source:?}"),
        })
    }
}

/// Commits one group's prepared stack under `config`.
pub(crate) fn commit_group(
    stack: GroupStack,
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<GroupPrepared, PreparedCommitError> {
    commit_group_where(stack, config, false)
}

/// Whether a narrow commit's store fits: its words, the largest run's packed
/// bytes at most, a card commit's price and a margin, within what is free.
fn narrow_commit_fits(words: u64, staging: u64, commit: u64, free: u64) -> bool {
    words
        .saturating_add(staging)
        .saturating_add(commit)
        .saturating_add(NARROW_COMMIT_MARGIN_BYTES)
        <= free
}

/// [`commit_group`] on the host, whatever a card would do
/// (`StackedCommitment::commit_on_host`): the same roots. What a verifier
/// derives the prepared roots with, so no card kernel sits on its path.
pub(crate) fn commit_group_on_host(
    stack: GroupStack,
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<GroupPrepared, Error> {
    commit_group_where(stack, config, true).map_err(Error::from)
}

fn commit_group_where(
    mut stack: GroupStack,
    config: &multilinear::whir_chain::ChainConfig,
    on_host: bool,
) -> Result<GroupPrepared, PreparedCommitError> {
    let (commitment, _) = stack.commit(config, on_host, None)?;
    Ok(GroupPrepared {
        group: stack.group,
        tables: stack.table_prefixes(),
        columns: std::sync::Arc::unwrap_or_clone(stack.columns),
        roots: commitment.roots(),
        commitment,
    })
}

impl GroupStack {
    /// Commits the stack while its columns and table triples stay available
    /// for a retry. `narrow_staged` enables packing and widening on the card
    /// when the ledger has room. `Some(true)` uses pinned staging.
    pub(crate) fn commit(
        &mut self,
        config: &multilinear::whir_chain::ChainConfig,
        on_host: bool,
        narrow_staged: Option<bool>,
    ) -> Result<
        (
            multilinear::stacked_eval::StackedCommitment<F>,
            Option<NarrowCommit>,
        ),
        PreparedCommitError,
    > {
        let layout = stark::multilinear_table::global_layout(&self.shapes(), config.format.stack)
            .map_err(|source| PreparedCommitError {
            group: None,
            source,
        })?;
        let borrowed = multilinear::stacking::borrow(&self.columns);
        // The card's budget is read only for a commit that may use the card:
        // reading it starts the backend, and a host commit (the verifier's)
        // must not reach the card at all.
        let budget = if on_host {
            0
        } else {
            multilinear::gpu::reserve_budget()
        };
        // Packed ahead (the level's host part) when it fits these columns; else
        // packed here.
        let mut packed = (narrow_staged.is_some()
            && !on_host
            && budget > 0
            && !multilinear::gpu::columns_disabled())
        .then(|| match self.packed.take().filter(|p| p.fits(&borrowed)) {
            Some(p) => Some((p, true)),
            None => multilinear::gpu::pack_store(&borrowed).map(|p| (p, false)),
        })
        .flatten()
        .map(|(store, ahead)| NarrowCommit {
            store,
            words: borrowed.iter().map(|c| c.len() as u64 * 8).sum(),
            sent: false,
            upload_secs: 0.0,
            packed_ahead: ahead,
        });
        let store = match packed.as_mut() {
            Some(p) => {
                let lens: Vec<usize> = borrowed.iter().map(|c| c.len()).collect();
                let staging = multilinear::narrow::store_staging_bound(
                    &lens,
                    multilinear::narrow::STORE_RUN_CELLS,
                );
                let price = multilinear::stacked_eval::commit_card_bytes(&layout, config);
                let free = budget.saturating_sub(multilinear::gpu::ledger_reserved());
                if narrow_commit_fits(p.words, staging, price, free) {
                    let t = Instant::now();
                    let store = if narrow_staged == Some(true) {
                        multilinear::gpu::upload_packed_store_staged(&p.store)
                    } else {
                        multilinear::gpu::upload_packed_store(&p.store)
                    }
                    .map(|(s, _)| s);
                    p.sent = store.is_some();
                    p.upload_secs = t.elapsed().as_secs_f64();
                    store
                } else {
                    None
                }
            }
            None => None,
        };
        let commitment = if on_host {
            multilinear::stacked_eval::StackedCommitment::<F>::commit_on_host(
                layout, &borrowed, config,
            )
        } else {
            multilinear::stacked_eval::StackedCommitment::<F>::commit(
                layout,
                &borrowed,
                store.as_ref().map(|s| (s, 0)),
                config,
            )
        }
        .map_err(|source| PreparedCommitError {
            group: Some(self.group),
            source,
        })?;
        // The store goes when this returns, before a retired stack is let go.
        Ok((commitment, packed))
    }
}

/// Every group's prepared commitment, in group order.
pub(crate) fn commit_groups(
    stacks: Vec<GroupStack>,
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<Vec<GroupPrepared>, Error> {
    stacks
        .into_iter()
        .map(|stack| commit_group(stack, config).map_err(Error::from))
        .collect()
}

/// [`commit_groups`] on the host ([`commit_group_on_host`]): the verifier's.
pub(crate) fn commit_groups_on_host(
    stacks: Vec<GroupStack>,
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<Vec<GroupPrepared>, Error> {
    stacks
        .into_iter()
        .map(|stack| commit_group_on_host(stack, config))
        .collect()
}

/// The prepared commitments' roots by group, in group order.
fn prepared_roots(prepared: &[GroupPrepared]) -> Vec<PreparedRoots> {
    prepared
        .iter()
        .map(|p| (p.group, p.roots.clone()))
        .collect()
}

/// The prover's prepared commitments over `columns` ([`prepared_tables`]) for
/// the partition `groups`, the deviations applied, the deviations in the block
/// prover's terms, and the seconds they took.
#[allow(clippy::type_complexity)]
fn prover_prepared(
    columns: Vec<PreparedColumns>,
    groups: &[Vec<u32>],
    config: &multilinear::whir_chain::ChainConfig,
    deviations: &Deviations,
) -> Result<
    (
        Vec<GroupPrepared>,
        Vec<multilinear_block::PreparedDeviation>,
        f64,
    ),
    Error,
> {
    let t = Instant::now();
    let originals: Vec<PreparedColumns> = if deviations.prepared_stack.is_empty() {
        Vec::new()
    } else {
        columns.clone()
    };
    let mut stacks = group_stacks(columns, groups)?;
    let mut touched: Vec<usize> = Vec::new();
    // Where table `air`'s block sits: its stack, and its columns' range there.
    let block_of = |stacks: &[GroupStack], air: usize| -> Option<(usize, std::ops::Range<usize>)> {
        stacks.iter().enumerate().find_map(|(k, stack)| {
            let mut at = 0usize;
            for &(_, table, n) in &stack.tables {
                if table == air {
                    return Some((k, at..at + n));
                }
                at += n;
            }
            None
        })
    };
    if deviations.other_prepared
        && let Some(stack) = stacks.first_mut()
    {
        let columns = std::sync::Arc::make_mut(&mut stack.columns);
        let mut column =
            std::mem::replace(&mut columns[0], Mle::constant(FieldElement::zero())).into_evals();
        column[0] += FieldElement::<F>::one();
        columns[0] = prepared_column(stack.group, column)?;
        touched.push(stack.group);
    }
    for tamper in &deviations.prepared_stack {
        match *tamper {
            StackTamper::Swap(a, b) => {
                let (ka, ra) = block_of(&stacks, a)
                    .ok_or_else(|| Error::Prover(format!("{a} is not prepared")))?;
                let (kb, rb) = block_of(&stacks, b)
                    .ok_or_else(|| Error::Prover(format!("{b} is not prepared")))?;
                if ka != kb || ra.len() != rb.len() {
                    return Err(Error::Prover(
                        "a swap within one stack, of equal blocks".into(),
                    ));
                }
                let columns = std::sync::Arc::make_mut(&mut stacks[ka].columns);
                for (i, j) in ra.zip(rb) {
                    columns.swap(i, j);
                }
                touched.push(stacks[ka].group);
            }
            StackTamper::ColumnsOf { table, from } => {
                let (k, range) = block_of(&stacks, table)
                    .ok_or_else(|| Error::Prover(format!("{table} is not prepared")))?;
                let source = &originals
                    .iter()
                    .find(|(t, _)| *t == from)
                    .ok_or_else(|| Error::Prover(format!("{from} is not prepared")))?
                    .1;
                if source.len() != range.len() {
                    return Err(Error::Prover("blocks of different widths".into()));
                }
                let group = stacks[k].group;
                let columns = std::sync::Arc::make_mut(&mut stacks[k].columns);
                for (i, column) in range.zip(source) {
                    columns[i] = prepared_column(group, column.clone())?;
                }
                touched.push(group);
            }
        }
    }
    let position_of = |air: usize| {
        groups
            .iter()
            .flatten()
            .position(|&t| t as usize == air)
            .ok_or_else(|| Error::Prover(format!("table {air} is in no group")))
    };
    let mut points: Vec<(usize, (usize, usize))> = Vec::new();
    for &(table, other) in &deviations.prepared_points {
        let (k, _) = block_of(&stacks, table)
            .ok_or_else(|| Error::Prover(format!("{table} is not prepared")))?;
        points.push((stacks[k].group, (position_of(table)?, position_of(other)?)));
        touched.push(stacks[k].group);
    }
    let prepared = commit_groups(stacks, config)?;
    touched.sort_unstable();
    touched.dedup();
    let tampered = touched
        .into_iter()
        .map(|group| {
            let open = prepared
                .iter()
                .position(|p| p.group == group)
                .expect("a touched group holds a stack");
            multilinear_block::PreparedDeviation {
                open,
                at_point_of: points
                    .iter()
                    .filter(|(g, _)| *g == group)
                    .map(|&(_, pair)| pair)
                    .collect(),
                consistent: true,
            }
        })
        .collect();
    Ok((prepared, tampered, t.elapsed().as_secs_f64()))
}

/// Proves a block in one proof.
#[cfg(test)]
pub(crate) fn prove_block_whir(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_with(
        elf_bytes,
        private_inputs,
        proof_options,
        format,
        options,
        &Deviations::default(),
    )
}

/// A prover's wrong LOCAL_BYTES tables ([`Deviations::local_bytes`]), each
/// proved honestly over: what one check alone must refuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum LocalBytesFault {
    #[default]
    None,
    /// `MU_ARE_BYTES` one more at the byte pair `(1, 2)`: a lookup received
    /// that no table sent — a false lookup's mirror. Only the group's local
    /// balance sees it.
    OneMoreReceived,
    /// `X ⊕ Y` one more at the first row no XOR lookup reads (`MU_XOR` zero
    /// there): the table is not the verifier's, its lookups still balance.
    /// Only the fixed-column check sees it.
    WrongUnusedXor,
}

/// What a test makes the prover do wrong, for the verifier to refuse. The
/// default is an honest prover.
#[derive(Default)]
pub(crate) struct Deviations {
    #[cfg(test)]
    pub(crate) replica_fault: Option<cluster::Fault>,
    /// Leave the first KECCAK_RND table out of the proof — its rows, its
    /// argument and its count — as a prover hiding an instance would. The
    /// first, because it holds real rounds: a table of padding rows alone
    /// carries nothing on the bus, and leaving one out is an honest proof.
    pub omit_first_keccak_rnd: bool,
    /// Prove group `g` on the fork of this index instead of `g`.
    pub fork_of: Option<fn(usize) -> usize>,
    /// Commit the first prepared stack over columns that differ from the
    /// program's in one entry (DECODE's, the first prepared table), as a prover
    /// of another program would, and open it consistently.
    pub other_prepared: bool,
    /// Commit the prepared stacks wrongly ([`StackTamper`]), opening each
    /// consistently.
    pub prepared_stack: Vec<StackTamper>,
    /// `(table, other)`, AIR indices: open `table`'s prepared block at `other`'s
    /// point (a table of its group and its height), consistently.
    pub prepared_points: Vec<(usize, usize)>,
    /// Under the batched argue: a group argued with faults, or every group
    /// argued on the host ([`multilinear_block::ArgueDeviation`]).
    pub argue: multilinear_block::ArgueDeviation,
    /// Under local lookups: phase A's lane runs the local argues
    /// (`Some(true)`) or leaves them to phase B (`Some(false)`), instead of
    /// the knob ([`LOCAL_LANE_ENV`]). The proof is the same.
    pub local_lane: Option<bool>,
    /// Under local lookups: every LOCAL_BYTES table made wrong
    /// ([`LocalBytesFault`]) and proved honestly over.
    pub local_bytes: LocalBytesFault,
    /// Faults in phase B's overlap ([`multilinear_block::OverlapFaults`]).
    pub overlap_faults: multilinear_block::OverlapFaults,
    /// Between the phases, the first narrow table's width map made wrong, so
    /// phase B widens other words than were committed
    /// ([`BlockCommitted::fault_narrow_width_map`]).
    pub narrow_width_map: bool,
    /// At the walk's end, the hand-off asked for everything, whatever the
    /// forecast ([`hand_off_need`]).
    pub hand_off_all: bool,
    /// The shadow regenerator's slicer drops the first op of this table's
    /// list ([`regen::ShadowRun::spawn`]): a regeneration bug, which the shadow
    /// must report and the proof must not see.
    pub regen_drop_one_op: Option<StreamTable>,
    /// Phase B takes the groups in this order, given their count, instead of
    /// the prove's own ([`multilinear_block::block_prove_in_order`]): every
    /// order proves the same bytes.
    pub phase_b_order: Option<fn(usize) -> Vec<usize>>,
    /// Route 2: the first group of a class is committed under the next
    /// class's label, as a prover lying about a group's class would.
    pub class_label_fault: bool,
    /// Route 2: this class's groups are sent to phase A at the finish, after
    /// every other group, in their close order: another commit order over the
    /// same partition, which must prove the same bytes.
    pub hold_class: Option<char>,
    /// Phase B takes the group of the most tables first (`Some(true)`) or
    /// keeps its own order (`Some(false)`), instead of the knob
    /// ([`phase_b_many_first`]).
    pub phase_b_many_first: Option<bool>,
    /// Live regeneration's faults ([`regen::LiveFaults`]): a regenerator that
    /// dies or deposits wrong columns, which phase B must refuse, never prove
    /// over.
    pub regen_faults: regen::LiveFaults,
    /// The rest's regenerator's faults (N3, [`regen::RestRun`]): as
    /// [`Self::regen_faults`], a table named by its place among the rest's
    /// dropped tables.
    pub rest_faults: regen::LiveFaults,
    /// Both regeneration windows fixed, in bytes (the streamed chunks', the
    /// rest's), instead of the knobs: a window of one byte admits only its
    /// frontier, so a phase-B order that takes a class out of its rank order
    /// cannot complete.
    pub regen_windows: Option<(u64, u64)>,
    /// The streamed groups phase B takes ahead of the rest's first
    /// ([`led_order`]), instead of the knob ([`regen::regen_lead`]).
    pub regen_lead: Option<usize>,
    /// Live regeneration left on under the slot plan ([`regen::regen_off`]), for the tests of its
    /// own parts that hold there.
    pub regen_under_slots: bool,
    /// A pause before each drop of a streamed chunk, so the streamed
    /// chunks' regenerator started early meets chunks whose fate phase A has
    /// not decided yet.
    pub streamed_drop_delay: Option<std::time::Duration>,
    /// The builder fails right after the finish (and after any early start):
    /// phase A ends in an error with the streamed chunks' regenerator
    /// running.
    pub abort_after_finish: bool,
    /// The rest handed on with BITWISE last, beside phase 4's count from the
    /// ops ([`WindowedTraceBuilder::rest_bitwise_last`]): what BITWISE's
    /// lookups from the tables are compared with.
    pub rest_bitwise_last: bool,
    /// The run's walkers instead of `LAMBDA_VM_BLOCK_WALKERS`'s (a test's
    /// own count, no environment read): an honest prover at another count.
    pub walkers: Option<usize>,
    /// Route 2: no up-front group-cap choice ([`Packer::slot_past_cap`]), so a
    /// block whose slot plan passes the cap reaches the group-cap retry
    /// ([`SlotPacking::Ordinary`]): an honest prover that takes the slow path.
    #[cfg(test)]
    pub(crate) skip_group_cap_choice: bool,
    /// BITWISE's lookups from LT's, BRANCH's and BYTEWISE's tables, BITWISE
    /// last (`Some(true)`), or from their ops in phase 4, BITWISE first
    /// (`Some(false)`), instead of the default (`None`: from the tables;
    /// [`bitwise_from_tables_or_default`]).
    pub bitwise_from_tables: Option<bool>,
    /// KECCAK_RND's tables handed on first (`Some(true)`) or the rest in AIR
    /// order (`Some(false)`), instead of the default (`None`: first;
    /// [`keccak_rnd_first_or_default`]).
    pub keccak_rnd_first: Option<bool>,
    /// The page tables handed on right after KECCAK_RND's (`Some(true)`) or
    /// in AIR order (`Some(false)`), instead of the knob ([`pages_first`]).
    pub pages_first: Option<bool>,
    /// The serial host work hoisted, instead of the knob
    /// (`LAMBDA_VM_HOST_HOIST`, [`HostHoist`]).
    pub host_hoist: Option<HostHoist>,
    /// The walk's cuts, instead of the knob (`LAMBDA_VM_WALK_CUTS`,
    /// [`WalkCuts`]).
    pub walk_cuts: Option<WalkCuts>,
    /// The finish's last jobs shortened, instead of the knob
    /// (`LAMBDA_VM_FINISH_EARLY`, [`FinishEarly`]).
    pub finish_early: Option<FinishEarly>,
    /// The run's AIR set built on a thread of its own while the first
    /// KECCAK_RND tables are laid out (`Some(true)`), or before the rest's
    /// first table (`Some(false)`), instead of the knob
    /// ([`rest_airs_beside`]).
    pub rest_airs_beside: Option<bool>,
    /// The packer closes its open group ahead of BITWISE when BITWISE would
    /// not fit it (`Some(true)`), or at BITWISE's arrival (`Some(false)`),
    /// instead of the knob ([`close_before_bitwise`]).
    pub close_before_bitwise: Option<bool>,
    /// The sliding finish starts the late families' tables first
    /// (`Some(true)`) or in hand-on order (`Some(false)`), instead of the knob
    /// ([`finish_late_first`]).
    pub finish_late_first: Option<bool>,
    /// KECCAK_RND's tables handed out during the windows (`Some(true)`) or
    /// built at the finish (`Some(false)`), instead of the knob
    /// ([`stream_keccak_rnd_records`]).
    pub stream_keccak_rnd: Option<bool>,
    /// KECCAK_RND's streamed tables in groups of their own (`Some(true)`) or
    /// among the other streamed chunks (`Some(false)`), instead of the knob
    /// ([`own_keccak_rnd_groups`]).
    pub keccak_rnd_own_groups: Option<bool>,
    /// With the AIR set built beside them, each early KECCAK_RND table laid
    /// out with the AIR named for the next table: an AIR the run's set does
    /// not have at that place, which the prove must refuse.
    #[cfg(test)]
    pub rest_airs_beside_misnamed: bool,
    /// The hand-out's counting on a thread of its own (`Some(true)`) or on
    /// the accumulator's (`Some(false)`), instead of the default (`None`: a
    /// thread of its own; [`WindowedTraceBuilder::count_handout_on_thread`]).
    pub handout_count_thread: Option<bool>,
    /// The host's memory target, in bytes, instead of the machine's
    /// ([`memory_target_bytes`]): 0 makes the `auto` rule want every table out.
    pub memory_target: Option<u64>,
    /// On the fixed-traces path ([`prove_traces`]), the tables committed
    /// without the prover's own check of their preprocessed columns against
    /// the program's, so a table whose program columns were edited reaches
    /// the verifier.
    #[cfg(test)]
    pub unchecked_preprocessed: bool,
    /// Whether the card fills KECCAK_RND from its records, instead of the
    /// knob ([`block_card_fill`]).
    pub card_fill: Option<bool>,
    /// With the card fill, each KECCAK_RND table's records start this many
    /// rows late ([`WindowedTraceBuilder::card_fill_records_fault`]): one
    /// wrong table, the same at both uploads and to any host reader, so the
    /// prover's own checks cannot tell it from the committed one.
    #[cfg(test)]
    pub card_fill_records_fault: usize,
    /// With the streamed CPU chunks held as records, each log's first source
    /// and written values XORed with this, and with row families' chunks held as their rows,
    /// each row's timestamp this much later (a SHIFT op's input)
    /// ([`WindowedTraceBuilder::card_fill_streamed_fault`]): one wrong table,
    /// the same at both uploads and to any host reader.
    #[cfg(test)]
    pub card_fill_streamed_fault: u64,
    /// Whether the card fills the streamed CPU chunks from their records,
    /// instead of the knob.
    pub card_fill_streamed: Option<bool>,
    /// Which row families' streamed chunks the card fills from their rows,
    /// instead of the knob; with both of the above set and this unset, none.
    pub card_fill_rows: Option<RowFamilies>,
    /// The room rule the streamed chunks held as records are admitted by,
    /// instead of the host's resident set against its pressure line.
    pub records_room: Option<crate::tables::trace_builder::RecordsRoom>,
    /// Whether streamed chunks held as records stay on the host instead of
    /// parking and dropping (`Some(true)`, the A/B control; `None` parks).
    pub records_keep: Option<bool>,
    /// Whether the word memory format's word families stream in chunks as
    /// the walk fills them, instead of the knob (`LAMBDA_VM_WORD_STREAM`).
    pub word_stream: Option<bool>,
    /// How the streamed word families' chunks leave the walk, instead of the
    /// knob (`LAMBDA_VM_WORD_CHUNKS`).
    pub word_chunks: Option<WordChunks>,
    /// Whether the executor's stream is lean, instead of the knob
    /// ([`EXEC_STREAM_ENV`]): `Some(true)` refused where it does not run.
    pub exec_stream_lean: Option<bool>,
    /// Whether phase A's head is stamped, instead of the knob
    /// ([`head_log::knob`]).
    pub head_log: Option<bool>,
    /// The trace alone: phase A drains each closed group as it comes instead
    /// of committing it, and the prove stops after the trace with
    /// [`HOST_ONLY`] ([`trace_block_host_only`]).
    pub host_only: bool,
    /// A smaller field-call cap for the streamed walk's budget, `(rows a
    /// table, tables)`, instead of the statement's: a test reaches the
    /// over-cap refusal with a few calls.
    pub field_call_cap: Option<(usize, usize)>,
    /// A smaller bn254 cap for the streamed walk's budget, `(call rows a
    /// table, call tables, step tables)`, instead of the statement's.
    pub bn254_cap: Option<(usize, usize, usize)>,
    /// The bn254 steps cut at this many rows a table instead of the
    /// producer's (`call_tables::BN254_STEPS_CUT`): a small block's chains
    /// cross step tables.
    pub bn254_steps_cut: Option<usize>,
    /// BLAKE2B_ROUND cut at this many rows a table instead of
    /// `tables::blake2b::ROUND_CUT_ROWS`: a small block's calls cross round tables
    /// and groups.
    pub blake2b_round_cut: Option<usize>,
    /// The BLAKE2B_ROUND admission's memory target instead of the host's
    /// ([`memory_target_bytes`]): a test's small block is admitted on a host
    /// under the base's 32 GiB. The regeneration target
    /// ([`Self::memory_target`]) is another reading and is left alone.
    pub blake2b_admission_target: Option<u64>,
}

/// What a host-only build ([`Deviations::host_only`]) drained: its groups,
/// tables and cells, and when the last group was drained (seconds since the
/// streamed prove started).
struct Drained {
    groups: usize,
    tables: usize,
    cells: u64,
    at: f64,
}

/// The error a host-only build stops with, once its trace is built.
pub(crate) const HOST_ONLY: &str = "host only";

/// A prepared stack committed wrongly, tables by AIR index.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum StackTamper {
    /// Two tables' blocks exchanged in their (common) group's stack.
    Swap(usize, usize),
    /// `table`'s block holds `from`'s prepared columns instead of its own.
    ColumnsOf { table: usize, from: usize },
}

#[cfg(test)]
pub(crate) fn prove_block_whir_with(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_inner(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        deviations,
        &|_, _| {},
        None,
        &|_| {},
    )
    .and_then(todays)
}

/// A proof of today's format, from the prove chain's: one under local
/// lookups is [`prove_block_whir_local`]'s, never handed out as today's.
fn todays(
    (proof, stamps): (BlockWhirProof, BlockStamps),
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    if !proof.local.is_empty() {
        return Err(Error::Prover(
            "a block under local lookups is proved by prove_block_whir_local".to_string(),
        ));
    }
    Ok((proof, stamps))
}

/// [`prove_block_whir`] under a format that argues local lookups per group
/// ([`BlockFormat::local_lookups`]): the proof carries every group's local
/// argue. Refuses any other format.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_block_whir_local(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_local_with(
        elf_bytes,
        private_inputs,
        proof_options,
        format,
        options,
        &Deviations::default(),
    )
}

/// [`prove_block_whir_local`] with a test's deviations.
#[cfg(test)]
pub(crate) fn prove_block_whir_local_with(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    if !format.local_lookups() {
        return Err(Error::Prover(
            "prove_block_whir_local proves a format with local lookups".to_string(),
        ));
    }
    prove_block_whir_inner(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        deviations,
        &|_, _| {},
        None,
        &|_| {},
    )
}

/// [`prove_block_whir_observed_groups`] under a format that argues local lookups
/// per group ([`BlockFormat::local_lookups`]): the proof carries every
/// group's local argue. Refuses any other format.
#[allow(clippy::too_many_arguments)]
pub fn prove_block_whir_local_observed_groups(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    on_statement: StatementObserver<'_>,
    on_group: GroupObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_local_observed_early(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        on_statement,
        None,
        on_group,
    )
}

/// [`prove_block_whir_local_observed_groups`], and with `early` the statement
/// predicted before phase A ends handed to it ([`early_statement`]): a
/// prediction its caller may use only once the final statement, handed to
/// `on_statement` as always, equals it in every field and its roots are
/// equal. The proof is the same.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_block_whir_local_observed_early(
    program: BlockProgram<'_>,
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    on_statement: StatementObserver<'_>,
    early: Option<StatementObserver<'_>>,
    on_group: GroupObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    if !format.local_lookups() {
        return Err(Error::Prover(
            "prove_block_whir_local proves a format with local lookups".to_string(),
        ));
    }
    prove_block_whir_inner(
        program,
        private_inputs,
        proof_options,
        format,
        options,
        &Deviations::default(),
        on_statement,
        early,
        on_group,
    )
}

/// What a caller is handed when the statement is final — after phase A,
/// before phase B: everything the recursion's programs are a function of, and
/// the prover's own prepared roots by group, in group order.
pub type StatementObserver<'a> = &'a (dyn Fn(BlockStatement<'_>, &[PreparedRoots]) + Sync);

/// A group with a prepared stack, and its stack's roots.
pub type PreparedRoots = (usize, Vec<multilinear::whir_commit::Commitment>);

/// What a caller is handed as each group's opening ends in phase B: that
/// group's share of the proof ([`multilinear_block::GroupOpened`]), so the
/// recursion's leaves over finished groups can start before phase B ends.
pub type GroupObserver<'a> = &'a (dyn Fn(multilinear_block::GroupOpened<'_, F, E>) + Sync);

/// Proves a block in one proof, calling `on_statement` as soon as the
/// statement is final, so a caller can derive the recursion's programs while
/// phase B runs, and `on_group` as each group's opening ends
/// ([`GroupObserver`]). The observers read; the proof is the same.
pub fn prove_block_whir_observed_groups(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    on_statement: StatementObserver<'_>,
    on_group: GroupObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_observed_early(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        on_statement,
        None,
        on_group,
    )
}

/// [`prove_block_whir_observed_groups`], and with `early` the predicted
/// statement handed to it as [`prove_block_whir_local_observed_early`] hands
/// it. The proof is the same.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_block_whir_observed_early(
    program: BlockProgram<'_>,
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    on_statement: StatementObserver<'_>,
    early: Option<StatementObserver<'_>>,
    on_group: GroupObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_inner(
        program,
        private_inputs,
        proof_options,
        format,
        options,
        &Deviations::default(),
        on_statement,
        early,
        on_group,
    )
    .and_then(todays)
}

/// The block's trace as the streamed prove builds it, each closed group
/// drained instead of committed ([`Deviations::host_only`]): a box harness's
/// measure of the host's own pace, with no card to wait for. Returns the
/// stamps and the line naming what was drained.
#[cfg(test)]
pub(crate) fn trace_block_host_only(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<(BlockStamps, String), Error> {
    let window_log2 = options
        .window_log2
        .ok_or_else(|| Error::Prover("a host-only build is a streamed one".into()))?;
    let program = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let mut stamps = BlockStamps::default();
    let deviations = Deviations {
        host_only: true,
        ..Default::default()
    };
    match prove_streamed(
        &program,
        elf_bytes,
        private_inputs,
        1usize << window_log2,
        proof_options,
        format,
        options,
        &deviations,
        SlotPacking::Plan,
        None,
        &|_, _| {},
        None,
        &|_| {},
        &mut stamps,
    ) {
        Err(Error::Prover(line)) if line.starts_with(HOST_ONLY) => Ok((stamps, line)),
        Err(e) => Err(e),
        Ok(_) => Err(Error::Prover(
            "a host-only build committed its groups".into(),
        )),
    }
}

/// [`prove_block_whir_observed_groups`] with a test's deviations and no group
/// observer.
#[cfg(test)]
pub(crate) fn prove_block_whir_observed_with(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    on_statement: StatementObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_inner(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        deviations,
        on_statement,
        None,
        &|_| {},
    )
    .and_then(todays)
}

/// The process's one-time pool lock duration, or zero before locking.
pub fn pinned_pool_lock_seconds() -> f64 {
    multilinear::pinned::stats().map_or(0.0, |pool| pool.lock_seconds)
}

/// Arm the page-locked pool before the block's build and commits.
fn lock_block_pool() {
    if let Some(pool) = multilinear::pinned::lock_pool() {
        eprintln!(
            "BLOCK PINNED POOL LOCKED: {} of {} bytes in {:.3}s at the prove's entry · map+advice {:.6}s · touch {:.6}s ({} threads) · register {:.6}s · AnonHugePages {} (smaps {:.6}s)",
            pool.locked,
            pool.bytes,
            pool.seconds,
            pool.map_seconds,
            pool.touch_seconds,
            pool.touch_threads,
            pool.register_seconds,
            pool.huge_page_bytes
                .map_or("unread".to_string(), |bytes| format!("{bytes} bytes")),
            pool.smaps_seconds,
        );
    }
}

/// The in-process cluster a test run asks for (`LAMBDA_VM_CLUSTER=inproc:N`,
/// [`multilinear_block::InprocWorkers`]): a test build's mode alone, so a
/// production build never reads the word.
#[cfg(test)]
fn inproc_workers() -> Result<Option<multilinear_block::InprocWorkers>, Error> {
    multilinear_block::InprocWorkers::from_env().map_err(Error::Prover)
}

/// Production builds prove on one machine's cards: no in-process cluster.
#[cfg(not(test))]
fn inproc_workers() -> Result<Option<multilinear_block::InprocWorkers>, Error> {
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn prove_block_whir_inner(
    program: BlockProgram<'_>,
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    on_statement: StatementObserver<'_>,
    early: Option<StatementObserver<'_>>,
    on_group: GroupObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    let inproc = inproc_workers()?;
    if inproc.is_none()
        && options.calibrated_memory(format)
        && deviations.memory_target.is_none()
        && !deviations.hand_off_all
        && options.regen.map_or_else(regen::regen_mode, Ok)? == regen::RegenMode::Auto
    {
        let pool = multilinear::pinned::configured_pool_bytes();
        let target = memory_target_bytes();
        if pool > target {
            return Err(Error::Prover(format!(
                "block memory target {:.2} GiB is below the estimated floor {:.2} GiB (pinned pool alone)",
                target as f64 / (1u64 << 30) as f64,
                pool as f64 / (1u64 << 30) as f64,
            )));
        }
    }
    lock_block_pool();
    // `LAMBDA_VM_CARD_ROWS` (the card-built rows): the card keeps no logs from
    // another prove, keeps this one's only until it ends, and the line below
    // counts this one's uploads alone.
    struct CardRowsGuard;
    impl Drop for CardRowsGuard {
        fn drop(&mut self) {
            multilinear::gpu::card_rows_end();
        }
    }
    multilinear::gpu::card_rows_begin();
    let card_rows = CardRowsGuard;
    let proved = prove_block_whir_body(
        program,
        private_inputs,
        proof_options,
        format,
        options,
        deviations,
        inproc,
        on_statement,
        early,
        on_group,
    );
    if let Some(line) = multilinear::gpu::card_rows_report() {
        eprintln!("{line}");
    }
    if let Some(peak) = multilinear::gpu::card_reserved_peak() {
        eprintln!("BLOCK CARD LEDGER PEAK: {peak} B promised at most in this process");
    }
    drop(card_rows);
    // The base is proved: the pool's free bytes are no longer room for its
    // allocations, and later readings (the recursion's) count them again.
    multilinear::pinned::retire_netting();
    // What the pool served this process so far, whichever path the prove took
    // (only the streamed one stamps it for the report).
    if let Some(p) = multilinear::pinned::stats() {
        eprintln!(
            "BLOCK PINNED POOL USED: {} of {} upload bytes from the pool · {} bytes handed out · {} pageable once spent · held now {}",
            p.upload_pinned,
            p.upload_bytes,
            p.carved_bytes,
            p.spilled_bytes,
            p.held_bytes
                .map_or("unread".to_string(), |b| format!("{b} bytes"))
        );
    }
    // The same tally by where the bytes come from (process wide so far).
    let sources = multilinear::pinned::upload_sources();
    if sources.iter().any(|&(_, bytes, _)| bytes > 0) {
        let parts: Vec<String> = sources
            .iter()
            .filter(|&&(_, bytes, _)| bytes > 0)
            .map(|&(name, bytes, pinned)| format!("{name} {pinned} of {bytes}"))
            .collect();
        eprintln!(
            "BLOCK UPLOAD SOURCES: bytes from the pool of the bytes uploaded, by source · {}",
            parts.join(" · ")
        );
    }
    if inproc.is_none() {
        return proved;
    }
    let (proof, stamps) = proved?;
    verify_cluster_base(&proof, program.elf, proof_options, format)?;
    Ok((proof, stamps))
}

fn verify_cluster_base(
    proof: &BlockWhirProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
) -> Result<(), Error> {
    if let Err(reason) =
        verify_block_whir_traced(proof, elf_bytes, proof_options, format, VerifierChecks::ALL)?
    {
        return Err(Error::Prover(format!(
            "the cluster base proof failed verification: {reason:?}"
        )));
    }
    Ok(())
}

/// Refuses page runs ([`BlockFormat::page_run_log2`]) past their cap. Its
/// prover and its verifier refuse alike.
pub(crate) fn check_memory_format(format: &BlockFormat) -> Result<(), Error> {
    use crate::tables::page_w::MAX_PAGE_RUN_LOG2;
    if format.page_run_log2 > MAX_PAGE_RUN_LOG2 {
        return Err(Error::Prover(format!(
            "page runs of 2^{} pages: at most 2^{MAX_PAGE_RUN_LOG2}",
            format.page_run_log2
        )));
    }
    Ok(())
}

/// The most pages a block statement can list under `format` when it can hold
/// `page_tables` page tables (its tables less every table its counts imply
/// besides the pages): a page table holds at most `2^page_run_log2` pages (one
/// with page runs off), so a page list longer than this can never be cut into
/// the statement's tables. It bounds the statement's runtime ranges before the
/// page list is built ([`Traces::page_configs_from_elf_and_runtime`]); the
/// exact table count is held once the list is cut ([`block_frame`]). A run
/// past its cap is refused before ([`check_memory_format`]); the shift is
/// clamped all the same.
pub(crate) fn max_block_pages(page_tables: usize, format: &BlockFormat) -> usize {
    let run = u32::from(
        format
            .page_run_log2
            .min(crate::tables::page_w::MAX_PAGE_RUN_LOG2),
    );
    page_tables.saturating_mul(1usize << run)
}

/// The block's page tables under `format`
/// ([`page_tables`](crate::tables::page_w::page_tables) of `page_configs` at
/// the format's page runs, [`BlockFormat::page_run_log2`]). The prover's AIR
/// set and the verifier's both cut their pages here.
pub(crate) fn block_page_tables(
    page_configs: &[crate::tables::page::PageConfig],
    format: &BlockFormat,
) -> Result<Vec<crate::tables::page_w::PageTable>, Error> {
    check_memory_format(format)?;
    crate::tables::page_w::page_tables(page_configs, format.page_run_log2).map_err(Error::Prover)
}

/// [`prove_block_whir_inner`] once the pool is locked.
#[allow(clippy::too_many_arguments)]
fn prove_block_whir_body(
    program: BlockProgram<'_>,
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    inproc: Option<multilinear_block::InprocWorkers>,
    on_statement: StatementObserver<'_>,
    early: Option<StatementObserver<'_>>,
    on_group: GroupObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    let mut stamps = BlockStamps::default();
    check_memory_format(format)?;
    let parsed = program.parse()?;

    let Some(window_log2) = options.window_log2 else {
        return Err(Error::Prover(
            "the block prover needs the windowed build (`window_log2`)".into(),
        ));
    };
    let prove = |stamps: &mut BlockStamps, packing: SlotPacking| {
        prove_streamed(
            parsed.as_ref(),
            program.elf,
            private_inputs,
            1usize << window_log2,
            proof_options,
            format,
            options,
            deviations,
            packing,
            inproc,
            on_statement,
            // The retry sends no early statement: the early replay is the slot plan's.
            early.filter(|_| packing == SlotPacking::Plan),
            on_group,
            stamps,
        )
    };
    let proof = match prove(&mut stamps, SlotPacking::Plan) {
        // The group-cap retry ([`SlotPacking::Ordinary`]): the slot plan passed the cap, the
        // ordinary packing may not. A slow path for rare blocks; a block that fits is untouched.
        Err(e) if ROUTE2_SLOT_GROUPS && e.to_string().contains(GROUP_CAP_REFUSAL) => {
            eprintln!(
                "ROUTE2 SLOT FALLBACK: the slot plan passed the group cap ({e}); proving again \
                 with the ordinary packing (the slot plan's page group kept)"
            );
            stamps = BlockStamps::default();
            prove(&mut stamps, SlotPacking::Ordinary)?
        }
        other => other?,
    };
    Ok((proof, stamps))
}

/// Cuts every KECCAK_RND table into tables of at most `2^rows_log2` rows, as
/// many as `padding` keeps ([`split_cut`]). A padding row sends
/// `ARE_BYTES[0, 0]` (`keccak_rnd::ARE_BYTES_PER_ROW` times), and BITWISE
/// counted those of the whole padded table, so the rows of the tables the cut
/// leaves out (padding rows alone) are taken back off its multiplicity.
pub(crate) fn split_keccak_rnd(
    traces: &mut Traces,
    rows_log2: usize,
    padding: CutPadding,
    form: crate::tables::keccak_rnd::KeccakRndForm,
) -> Result<(), Error> {
    let rows = 1usize << rows_log2;
    let mu = crate::tables::keccak_rnd::cols::MU;
    let before: usize = traces.keccak_rnds.iter().map(|t| t.num_rows()).sum();
    traces.keccak_rnds = std::mem::take(&mut traces.keccak_rnds)
        .into_iter()
        .flat_map(|table| split_cut(table, rows, mu, padding))
        .collect();
    let after: usize = traces.keccak_rnds.iter().map(|t| t.num_rows()).sum();
    let left_out = before - after;
    crate::tables::bitwise::take_back_multiplicity(
        &mut traces.bitwise,
        crate::tables::bitwise::BitwiseOperation::byte_op(
            crate::tables::bitwise::BitwiseOperationType::AreBytes,
            0,
            0,
        ),
        (left_out * form.bitwise_are_bytes_per_row()) as u64,
    )
}

/// Cuts every ECDAS table into tables of at most `2^rows_log2` rows, as many
/// as `padding` keeps ([`split_cut`]): a cut may fall inside one scalar
/// multiplication, whose steps chain through the Ecdas bus alone
/// ([`BLOCK_ECDAS_ROWS_LOG2`]).
pub(crate) fn split_ecdas(
    traces: &mut Traces,
    rows_log2: usize,
    padding: CutPadding,
    form: crate::tables::ecdas::EcdasForm,
) {
    let rows = 1usize << rows_log2;
    let mu = form.mu();
    traces.ecdases = std::mem::take(&mut traces.ecdases)
        .into_iter()
        .flat_map(|table| split_cut(table, rows, mu, padding))
        .collect();
}

/// Cuts every KECCAK table into tables of at most `2^rows_log2` rows, as many
/// as `padding` keeps ([`split_cut`]): a row is one whole permutation call, so
/// a cut falls between calls ([`BLOCK_KECCAK_ROWS_LOG2`]).
pub(crate) fn split_keccak(traces: &mut Traces, rows_log2: usize, padding: CutPadding) {
    let rows = 1usize << rows_log2;
    // KECCAK's tables are KECCAK_W's.
    let mu = crate::tables::keccak_w::cols::MU;
    traces.keccaks = std::mem::take(&mut traces.keccaks)
        .into_iter()
        .flat_map(|table| split_cut(table, rows, mu, padding))
        .collect();
}

/// Cuts every COPY table into tables of at most `2^rows_log2` rows, as many as
/// `padding` keeps ([`split_cut`]): a cut may fall inside one call, whose rows
/// chain through the CopyWordNext bus alone ([`BLOCK_COPY_ROWS_LOG2`]).
pub(crate) fn split_copy(traces: &mut Traces, rows_log2: usize, padding: CutPadding) {
    let rows = 1usize << rows_log2;
    // COPY's tables are COPY_W's.
    let mu = crate::tables::copy_w::cols::MU;
    traces.copies = std::mem::take(&mut traces.copies)
        .into_iter()
        .flat_map(|table| split_cut(table, rows, mu, padding))
        .collect();
}

/// The block's proof over traces already built (and the chunked tables already
/// split). `release_rows` lets each table's row-major copy go as its columns
/// are taken — what a prove does; a test proving the same traces twice keeps
/// them. Adds `prep`, `phase_a`, `phase_b` and the groups to `stamps`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn prove_traces(
    program: &Elf,
    elf_bytes: &[u8],
    traces: &mut Traces,
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    release_rows: bool,
    on_statement: StatementObserver<'_>,
    stamps: &mut BlockStamps,
) -> Result<BlockWhirProof, Error> {
    let inproc = inproc_workers()?;
    let proof = prove_traces_with_cluster(
        program,
        elf_bytes,
        traces,
        proof_options,
        format,
        options,
        deviations,
        inproc,
        release_rows,
        on_statement,
        stamps,
    )?;
    if inproc.is_some() {
        verify_cluster_base(&proof, elf_bytes, proof_options, format)?;
    }
    Ok(proof)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn prove_traces_with_cluster(
    program: &Elf,
    elf_bytes: &[u8],
    traces: &mut Traces,
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    inproc: Option<multilinear_block::InprocWorkers>,
    release_rows: bool,
    on_statement: StatementObserver<'_>,
    stamps: &mut BlockStamps,
) -> Result<BlockWhirProof, Error> {
    let t = Instant::now();
    let table_counts = traces.table_counts();
    validate_block_counts(&table_counts)?;
    // The retired fused tables: none, their pair kept in the statement.
    let fused_memory = [0u64; 2];
    let words = traces.word_counts();
    let word_memory = words.map(|n| n as u64);
    let call_tables = traces.call_counts();
    let calls = crate::call_tables::call_tables_of(&call_tables)?;
    let runtime_page_ranges = traces.runtime_page_ranges();
    let num_private_input_pages = traces
        .page_configs
        .iter()
        .filter(|c| c.is_private_input)
        .count();
    let public_output = traces.public_output_bytes.clone();

    let inputs = BlockAirInputs::new(
        proof_options,
        program,
        crate::cpu_heights_from_traces(traces),
        &public_output,
    )?;
    let mut airs = block_airs(
        program,
        proof_options,
        &table_counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory_at(
        proof_options,
        words,
        &traces.page_configs,
        format.page_run_log2,
    )?;
    airs.with_call_tables(proof_options, &calls)?;
    check_page_traces(&airs, traces.pages.len())?;
    check_table_count(airs.air_refs().len())?;

    let prepared_columns = prepared_tables(&airs, &traces.page_configs, format)?;
    let pairs = airs.air_trace_pairs(traces);
    let shapes = crate::multilinear_prove::shapes_of(&pairs)?;
    let table_num_vars: Vec<u8> = shapes.iter().map(|&(_, n)| n as u8).collect();
    let config = format.chain_config(&shapes);
    let sizes = multilinear_block::block_groups(&shapes, config.format.stack, format.group_polys)
        .map_err(|e| Error::Prover(format!("{e:?}")))?;
    check_group_count(sizes.len(), format.max_groups)?;
    // Route 2: each group committed under the label the default verifier
    // derives from the statement (its class and rank, [`slot_plan::frame_labels`]),
    // not under its index; the in-process cluster labels by owner and keeps it.
    let labels = if ROUTE2_SLOT_GROUPS && inproc.is_none() {
        let refs = airs.air_refs();
        let mut at = 0usize;
        let tables: Vec<Vec<(String, usize, usize)>> = sizes
            .iter()
            .map(|&size| {
                let group = (at..at + size)
                    .map(|i| (slot_plan::kind_of(refs[i].name()), shapes[i].0, shapes[i].1))
                    .collect();
                at += size;
                group
            })
            .collect();
        let table = multilinear_block::GroupLabels::default();
        for (index, label) in slot_plan::labels_of_groups(&tables, config.format.stack)
            .map_err(Error::Prover)?
            .into_iter()
            .enumerate()
        {
            table.set(index, label);
        }
        Some(table)
    } else {
        None
    };

    stamps.tables = pairs.len();
    stamps.cells = shapes.iter().map(|&(w, n)| w << n).sum();
    stamps.prep += t.elapsed().as_secs_f64();

    // The pairs, cut into the groups phase A commits: a producer lays each
    // group's tables out (its tables in parallel) while the card commits the
    // group before it.
    let mut groups_of_pairs: Vec<Vec<(crate::AirTracePair<'_>, (usize, usize))>> =
        Vec::with_capacity(sizes.len());
    {
        let mut pairs = pairs.into_iter().zip(shapes.iter().copied());
        for &size in &sizes {
            groups_of_pairs.push(pairs.by_ref().take(size).collect());
        }
    }
    // The groups are contiguous runs in table order here.
    let groups: Vec<Vec<u32>> = {
        let mut at = 0u32;
        sizes
            .iter()
            .map(|&size| {
                let group = (at..at + size as u32).collect();
                at += size as u32;
                group
            })
            .collect()
    };
    let tag = block_format_tag(format);
    crate::block_whir::checked_base(&format.zf.base)?;
    let proof = {
        let mut transcript = multilinear::whir_hash::whir_sponge();
        let statement = BlockStatement {
            table_num_vars: &table_num_vars,
            runtime_page_ranges: &runtime_page_ranges,
            table_counts: &table_counts,
            public_output: &public_output,
            num_private_input_pages,
            groups: &groups,
            fused_memory,
            word_memory,
            call_tables: &call_tables,
            split: None,
        };
        let replay =
            block_phase_b_statement(inproc, &mut transcript, statement, &tag, elf_bytes, &config)?;
        let t = Instant::now();
        let check_preprocessed = !deviations.unchecked_preprocessed;
        let (block, produced) = std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let producer = scope.spawn(move || -> Result<f64, Error> {
                let mut busy = 0.0;
                for (index, group) in groups_of_pairs.into_iter().enumerate() {
                    let t = Instant::now();
                    let tables = group
                        .into_par_iter()
                        .map(|((air, trace, _), shape)| {
                            table_of_checked(air, trace, shape, release_rows, check_preprocessed)
                        })
                        .collect::<Result<Vec<_>, Error>>()?;
                    busy += t.elapsed().as_secs_f64();
                    if tx
                        .send(CommitAssignment {
                            index,
                            tables,
                            witness: Vec::new(),
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                Ok(busy)
            });
            let mut assignments = CommitAssignments::from(&rx);
            let block = match labels {
                None => BlockCommitted::commit_streamed::<multilinear::whir_hash::WhirSponge>(
                    &mut assignments,
                    &sizes,
                    &config,
                    options.drop_levels,
                    options.narrow,
                    options.upload_ahead,
                ),
                Some(labels) => {
                    BlockCommitted::commit_groups_labeled::<multilinear::whir_hash::WhirSponge>(
                        (&mut assignments).take(sizes.len()),
                        &config,
                        options.drop_levels,
                        options.narrow,
                        options.upload_ahead,
                        None,
                        None,
                        multilinear_block::CsProbe::default(),
                        None,
                        Some(labels),
                    )
                    .and_then(|block| {
                        // As `commit_streamed`: a producer that stopped early is refused.
                        if block.sizes() != sizes.as_slice() {
                            return Err(multilinear::Error::QueryCountMismatch {
                                expected: sizes.len(),
                                got: block.sizes().len(),
                            });
                        }
                        Ok(block)
                    })
                }
            };
            let block = assignments.finish(block);
            drop(rx);
            (block, producer.join())
        });
        // The producer's error names the cause; a commit that ran out of
        // groups only says that it did.
        let produced =
            produced.map_err(|_| Error::Prover("the block's table producer panicked".into()))??;
        let mut block = block.map_err(|e| Error::Prover(format!("{e:?}")))?;
        if deviations.narrow_width_map && !narrow_width_fault(&mut block) {
            return Err(Error::Prover("no narrow table to break".into()));
        }
        stamps.prep += produced;
        stamps.phase_a = t.elapsed().as_secs_f64();
        let (prepared, tampered, derive) =
            prover_prepared(prepared_columns, &groups, &config, deviations)?;
        stamps.prepared = (prepared.len(), derive);
        on_statement(statement, &prepared_roots(&prepared));
        let borrowed: Vec<Vec<&Mle<F>>> = prepared
            .iter()
            .map(|p| multilinear::stacking::borrow(&p.columns))
            .collect();
        let openings: Vec<multilinear_block::BlockPrepared<'_, F>> = prepared
            .iter()
            .zip(&borrowed)
            .map(|(p, columns)| multilinear_block::BlockPrepared {
                joint_prefix: false,
                card: 0,
                group: p.group,
                tables: p.tables.clone(),
                commitment: (&p.commitment).into(),
                columns,
                packed: None,
            })
            .collect();
        let t = Instant::now();
        let paths_before = multilinear::whir_commit::top_path_counts();
        let routes_before = multilinear::whir_commit::top_path_routes();
        let widens_before = multilinear::narrow::host_widens();
        let fills_before = multilinear::records::fills();
        let times_before = multilinear::records::upload_times();
        let identity = |g: usize| g;
        let fork_of: &dyn Fn(usize) -> usize = match &deviations.fork_of {
            Some(f) => f,
            None => &identity,
        };
        if probe_first_groups()?.is_some() {
            return Err(Error::Prover(
                "W3_PROBE_FIRST_GROUPS orders a streamed prove's phase B only".into(),
            ));
        }
        stamps.phase_b_overlap = options.phase_b_overlap != multilinear_block::PhaseBOverlap::Off;
        stamps.phase_b_pinned = options.phase_b_overlap == multilinear_block::PhaseBOverlap::Pinned;
        let phase_b_sched = phase_b_sched_from_env();
        stamps.phase_b_sched = phase_b_sched;
        let readbacks_before = multilinear::gpu::background_readbacks();
        if let Some((workers, statement)) = replay {
            let refs = airs.air_refs();
            let fixed = cluster_preprocessed(&groups, |i| refs.get(i).copied())?;
            block.set_inproc(workers, statement, fixed);
        }
        let (proof, argues, prepared_openings, groups, commit_ood, _) =
            multilinear_block::block_prove_on_forks::<_, _, _>(
                block
                    .with_phase_b_overlap(phase_b_overlap(options))
                    .with_overlap_faults(deviations.overlap_faults)
                    .with_sched_stamps(phase_b_sched),
                &config,
                &mut transcript,
                &openings,
                &tampered,
                fork_of,
                &deviations.argue,
            )
            .map_err(|e| Error::Prover(format!("{e:?}")))?;
        stamps.phase_b = t.elapsed().as_secs_f64();
        let readbacks_after = multilinear::gpu::background_readbacks();
        stamps.background_readbacks = (
            readbacks_after.0 - readbacks_before.0,
            readbacks_after.1 - readbacks_before.1,
            readbacks_after.2,
        );
        let paths_after = multilinear::whir_commit::top_path_counts();
        stamps.top_paths = (
            paths_after.0 - paths_before.0,
            paths_after.1 - paths_before.1,
        );
        let routes_after = multilinear::whir_commit::top_path_routes();
        stamps.top_routes = (
            (
                routes_after.0.0 - routes_before.0.0,
                routes_after.0.1 - routes_before.0.1,
            ),
            (
                routes_after.1.0 - routes_before.1.0,
                routes_after.1.1 - routes_before.1.1,
            ),
        );
        stamps.drop_levels = Some(options.drop_levels);
        let widens_after = multilinear::narrow::host_widens();
        stamps.narrow = options.narrow;
        stamps.host_widens = (
            widens_after.0 - widens_before.0,
            widens_after.1 - widens_before.1,
        );
        let fills_after = multilinear::records::fills();
        stamps.records_fills = (
            fills_after.0 - fills_before.0,
            fills_after.1 - fills_before.1,
        );
        let ((widens, widen_s), (fills, fill_s)) = multilinear::records::upload_times();
        stamps.upload_times = (
            (widens - times_before.0.0, widen_s - times_before.0.1),
            (fills - times_before.1.0, fill_s - times_before.1.1),
        );
        stamps.groups = groups;
        (proof, argues, prepared_openings, commit_ood)
    };

    Ok(BlockWhirProof {
        proof: proof.0,
        table_num_vars,
        runtime_page_ranges,
        table_counts,
        public_output,
        num_private_input_pages,
        groups,
        prepared: proof.2,
        argues: proof.1,
        commit_ood: proof.3,
        fused_memory,
        word_memory,
        call_tables,
        local: Vec::new(),
        split: None,
    })
}

/// One AIR per streamed table type, alive for the whole prove: a streamed
/// chunk is laid out (and its layout borrows its AIR) before the run's AIR set
/// exists. Every chunk of a type has the same AIR as the run's `TYPE[i]` — the
/// set builds them all with the same constructor — and the verifier checks the
/// result against its own set.
struct StreamAirs {
    trace_seed: crate::tables::trace_hash::Seed,
    hash_witness: bool,
    /// The form the streamed chunks are written in (G-pack, `tables::gpack`).
    form: TraceForm,
    /// One CPU AIR a streamed CPU chunk, built on first use: chunk `k` is the
    /// block's CPU table `k`, every one before it full, so its timestamps start
    /// at `4·k·cpu_rows` (`tables::cpu::timestamp_bases`) and its preprocessed
    /// TIMESTAMP is the column of its height. A CPU AIR is per table since main's
    /// preprocessed timestamp, and the argue reads the AIR a chunk was laid out
    /// with. In pages of [`CPU_AIR_PAGE`], each allocated on first use, so a
    /// short chunk height does not allocate a slot for every table the row
    /// bound allows up front.
    cpus: Vec<std::sync::OnceLock<Box<[std::sync::OnceLock<crate::VmAir>]>>>,
    /// The CPU chunk height (`MaxRowsConfig::cpu`).
    cpu_rows: usize,
    /// The first CPU row of the range ([`Self::set_cpu_start`]): set before
    /// the first chunk is laid out, late under a count pass's cut.
    cpu_start: std::sync::atomic::AtomicUsize,
    opts: ProofOptions,
    /// MEMW_R's chunks' AIR: the residual register table's, as
    /// [`crate::block_airs`] builds it for the verifier.
    memw_register: crate::VmAir,
    lt: crate::VmAir,
    shift: crate::VmAir,
    keccak_rnd: crate::VmAir,
    /// The word families' AIRs ([`StreamTable::WORDS`]' order), for their
    /// streamed chunks.
    words: [crate::VmAir; 7],
    /// KECCAK_RND's form, and the LOCAL_BYTES AIR its local lookups' groups
    /// end with ([`BlockFormat::local_lookups`]).
    keccak_rnd_form: crate::tables::keccak_rnd::KeccakRndForm,
    local_bytes: crate::VmAir,
}

type DynAir = dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>;

/// CPU AIR slots per page of [`StreamAirs`]'s CPU tables.
const CPU_AIR_PAGE: usize = 256;

impl StreamAirs {
    fn new(
        opts: &ProofOptions,
        form: TraceForm,
        cpu_rows: usize,
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm,
    ) -> Self {
        use crate::table_airs::*;
        // As many CPU tables as a run's rows allow (`tables::cpu::MAX_CPU_ROWS`).
        let most = (crate::tables::cpu::MAX_CPU_ROWS as usize).div_ceil(cpu_rows.max(1));
        Self {
            trace_seed: None,
            hash_witness: true,
            form,
            cpus: (0..most.div_ceil(CPU_AIR_PAGE))
                .map(|_| std::sync::OnceLock::new())
                .collect(),
            cpu_rows,
            cpu_start: std::sync::atomic::AtomicUsize::new(0),
            opts: opts.clone(),
            memw_register: Box::new(create_register_residual_air(opts)),
            lt: Box::new(create_lt_air(opts)),
            shift: Box::new(create_shift_air(opts)),
            keccak_rnd: Box::new(create_keccak_rnd_air_for(opts, keccak_rnd)),
            words: [
                Box::new(crate::table_airs::create_mem_load8_air(opts)),
                Box::new(crate::table_airs::create_mem_store8_air(opts)),
                Box::new(crate::table_airs::create_mem_loadw_air(opts)),
                Box::new(crate::table_airs::create_mem_storew_air(opts)),
                Box::new(crate::table_airs::create_mem_load2w_air(opts)),
                Box::new(crate::table_airs::create_mem_store2w_air(opts)),
                Box::new(crate::table_airs::create_memw_w_air(opts)),
            ],
            keccak_rnd_form: keccak_rnd,
            local_bytes: Box::new(create_local_bytes_air(opts)),
        }
    }

    /// The range's first CPU row: before its first CPU chunk is laid out.
    pub(super) fn set_cpu_start(&self, row: usize) {
        self.cpu_start
            .store(row, std::sync::atomic::Ordering::Release);
    }

    /// A laid-out table's local sends counted ([`local_bytes::local_counts_of`]),
    /// on the thread that laid it out; `None` outside local lookups or for a
    /// table with none.
    fn local_counts(&self, table: &CommittedTable<'_, F, E>) -> Result<Option<LocalCounts>, Error> {
        local_counts_under(self.keccak_rnd_form, table)
    }

    /// The AIR streamed chunk `index` of `table`, `height` rows, is laid out
    /// with: the family's, or CPU table `index`'s own.
    fn of_chunk(&self, table: StreamTable, index: usize, height: usize) -> Result<&DynAir, Error> {
        if let Some(air) = self.of(table) {
            return Ok(air);
        }
        let page = self.cpus.get(index / CPU_AIR_PAGE).ok_or_else(|| {
            Error::Prover(format!("CPU chunk {index} is past the run's row bound"))
        })?;
        let page = page.get_or_init(|| {
            (0..CPU_AIR_PAGE)
                .map(|_| std::sync::OnceLock::new())
                .collect()
        });
        Ok(page[index % CPU_AIR_PAGE]
            .get_or_init(|| {
                let cpu_start = self.cpu_start.load(std::sync::atomic::Ordering::Acquire);
                let ts_base = crate::tables::cpu::TIMESTAMP_STRIDE
                    * (cpu_start + index * self.cpu_rows) as u64;
                let opts = &self.opts;
                let name = format!("CPU[{index}]");
                let columns: std::sync::Arc<
                    dyn Fn() -> Vec<Vec<crate::tables::types::FE>> + Send + Sync,
                > = std::sync::Arc::new(move || vec![crate::tables::cpu::timestamp_column(height)]);
                let cols = crate::tables::cpu::NUM_PRECOMPUTED_COLS;
                Box::new(
                    crate::table_airs::create_cpu_air(opts, ts_base)
                        .with_name(&name)
                        .with_preprocessed_columns(cols, columns),
                ) as crate::VmAir
            })
            .as_ref())
    }

    /// The family's AIR, for every streamed family but CPU, whose AIR is a
    /// table's own ([`Self::of_chunk`]).
    fn of(&self, table: StreamTable) -> Option<&DynAir> {
        Some(match table {
            StreamTable::Cpu => return None,
            StreamTable::MemwRegister => self.memw_register.as_ref(),
            StreamTable::Lt => self.lt.as_ref(),
            StreamTable::Shift => self.shift.as_ref(),
            StreamTable::KeccakRnd => self.keccak_rnd.as_ref(),
            word => self.words[word.word_family()?].as_ref(),
        })
    }
}

/// A laid-out table's local sends counted under `form`
/// ([`local_bytes::local_counts_of`]); `None` when `form` sends no local
/// lookup or the table sends none.
fn local_counts_under(
    form: crate::tables::keccak_rnd::KeccakRndForm,
    table: &CommittedTable<'_, F, E>,
) -> Result<Option<LocalCounts>, Error> {
    if !form.byte_lookups_local() {
        return Ok(None);
    }
    local_bytes::local_counts_of(table, form).map_err(Error::Prover)
}

/// Each table's digest ([`multilinear_block::table_digest`]) in the block's
/// table order (`groups` concatenated), for the groups that hold a local
/// sender; every other table's is never read and stays zero. `air_of(i)` is
/// table `i`'s AIR, `shapes[i]` its `(width, height in variables)`. The
/// preprocessed count is the AIR's. Read by the prover's check of its own
/// digests, the cluster coordinator and the recursion's plan; the host
/// verifier computes each local group's digests from its own statements
/// (`multilinear_block::statement_digests`), which carry the same words.
pub(crate) fn local_digests<'r, T>(
    groups: &[Vec<u32>],
    shapes: &[(usize, usize)],
    air_of: impl Fn(usize) -> Option<AirRef<'r>>,
) -> Result<Vec<multilinear_block::TableDigest>, Error>
where
    T: crypto::fiat_shamir::is_transcript::IsTranscript<E> + Default,
{
    let mut digests = Vec::new();
    // Tables of one definition share a digest: hashed once. The key is the
    // digest's every input — the interaction list (its address and its
    // length: every table with no interaction shares the one empty list),
    // the height, the width and the preprocessed count — so two tables
    // share a digest only when their digests are the same.
    type Key = (usize, usize, usize, usize, usize);
    let mut seen: Vec<(Key, multilinear_block::TableDigest)> = Vec::new();
    for group in groups {
        let airs: Vec<AirRef<'r>> = group
            .iter()
            .map(|&i| {
                air_of(i as usize).ok_or_else(|| Error::Prover(format!("table {i} has no AIR")))
            })
            .collect::<Result<_, _>>()?;
        let local = airs
            .iter()
            .any(|air| local_bytes::sends_local(air.bus_interactions()));
        for (&i, air) in group.iter().zip(&airs) {
            if !local {
                digests.push([0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES]);
                continue;
            }
            let &(width, num_vars) = shapes
                .get(i as usize)
                .ok_or_else(|| Error::Prover(format!("table {i} has no shape")))?;
            let preprocessed = if air.is_preprocessed() {
                air.num_precomputed_columns()
            } else {
                0
            };
            let key = (
                air.bus_interactions().as_ptr() as usize,
                air.bus_interactions().len(),
                num_vars,
                width,
                preprocessed,
            );
            let digest = match seen.iter().find(|(k, _)| *k == key) {
                Some((_, digest)) => *digest,
                None => {
                    let digest = multilinear_block::table_digest::<E, T>(
                        num_vars,
                        width,
                        preprocessed,
                        air.bus_interactions(),
                    );
                    seen.push((key, digest));
                    digest
                }
            };
            digests.push(digest);
        }
    }
    Ok(digests)
}

/// [`Deviations::narrow_width_map`]: the first narrow table's width map
/// made wrong ([`multilinear_block::BlockCommitted::fault_narrow_width_map`]).
/// Returns whether a table was there to break. The fault exists only in a
/// test build; a release prover asked for it breaks nothing and refuses.
fn narrow_width_fault(block: &mut multilinear_block::BlockCommitted<'_, F, E>) -> bool {
    #[cfg(any(test, feature = "test-faults"))]
    {
        block.fault_narrow_width_map()
    }
    #[cfg(not(any(test, feature = "test-faults")))]
    {
        let _ = block;
        false
    }
}

/// The name the run's AIR set gives chunk `index` of a streamed table.
fn stream_name(table: StreamTable, index: usize) -> String {
    format!("{}[{index}]", stream_base(table))
}

/// A streamed table's AIR name, without the chunk's index.
fn stream_base(table: StreamTable) -> &'static str {
    match table {
        StreamTable::Cpu => "CPU",
        StreamTable::MemwRegister => "MEMW_R",
        StreamTable::Lt => "LT",
        StreamTable::Shift => "SHIFT",
        StreamTable::KeccakRnd => "KECCAK_RND",
        StreamTable::MemLoad8 => "MEM_LOAD8",
        StreamTable::MemStore8 => "MEM_STORE8",
        StreamTable::MemLoadW => "MEM_LOADW",
        StreamTable::MemStoreW => "MEM_STOREW",
        StreamTable::MemLoad2W => "MEM_LOAD2W",
        StreamTable::MemStore2W => "MEM_STORE2W",
        StreamTable::MemwW => "MEMW_W",
    }
}

/// What the builder thread reports when the run is built: when its windows
/// were all collected and when the run was built (seconds since the prove
/// started), how many chunks it handed out, the windows' stamps and `finish`'s
/// phase marks.
type BuilderReport = (
    f64,
    f64,
    usize,
    WindowStamps,
    Vec<(String, f64)>,
    Option<crate::tables::trace_builder::RestRegen>,
);

/// What the builder thread hands the layout thread.
enum Built {
    Job(Box<ChunkJob>),
    Rest(Box<Traces>),
    /// The rest streamed ([`BlockOptions::finish_stream`]).
    Stream(Box<RestStream>),
}

/// The rest as the finish streams it: the header (what the statement reads,
/// and the run's AIRs) and, in AIR order, each table or streamed chunk's slot.
struct RestStream {
    header: crate::tables::trace_builder::RestHeader,
    tables: std::sync::mpsc::Receiver<crate::tables::trace_builder::Emitted>,
    /// The rows the finish states, when an early statement is asked for
    /// ([`early_statement`]).
    rows: Option<std::sync::mpsc::Receiver<crate::tables::trace_builder::RowsNote>>,
}

/// The rest as the layout thread receives it.
enum RestIn {
    Whole(Box<Traces>),
    Stream(Box<RestStream>),
}

/// The rest's tables as they stream in, checked against the run's AIRs: each
/// the next AIR in the order the finish hands them on (AIR order, or BITWISE
/// last: [`crate::tables::trace_builder::RestHeader::bitwise_last`], with
/// KECCAK_RND's first:
/// [`crate::tables::trace_builder::RestHeader::keccak_rnd_first`]), a
/// streamed chunk's slot or a table of that AIR's width, and every AIR
/// reached. A table's height is checked where it is laid
/// out ([`layout_of`]).
struct RestOrder {
    widths: Vec<usize>,
    /// The positions in the order the finish hands them on
    /// ([`crate::tables::trace_builder::hand_on_order_first`]).
    due: Vec<usize>,
    next: usize,
}

impl RestOrder {
    /// The rest's tables of `widths` columns, due in AIR order, or with the
    /// first (BITWISE) after every other when `bitwise_last`.
    #[cfg(test)]
    fn new(widths: Vec<usize>, bitwise_last: bool) -> Self {
        Self::with_first(widths, &[], bitwise_last)
    }

    /// [`Self::new`], with the positions `first` (ascending) due before every
    /// other ([`crate::tables::trace_builder::hand_on_order_first`]).
    fn with_first(widths: Vec<usize>, first: &[usize], bitwise_last: bool) -> Self {
        let due = crate::tables::trace_builder::hand_on_order_first(
            widths.len(),
            first,
            bitwise_last.then_some(0),
        );
        Self {
            widths,
            due,
            next: 0,
        }
    }

    fn admit(&mut self, position: usize, width: Option<usize>) -> Result<(), Error> {
        let want = *self.widths.get(position).ok_or_else(|| {
            Error::Prover(format!(
                "the rest's table {position} is past the run's {} tables",
                self.widths.len()
            ))
        })?;
        let due = self.due.get(self.next).copied();
        if Some(position) != due {
            return Err(Error::Prover(format!(
                "the rest's table {position} came where table {} was due",
                due.map_or("none".to_string(), |d| d.to_string())
            )));
        }
        if let Some(width) = width
            && width != want
        {
            return Err(Error::Prover(format!(
                "the rest's table {position}: {width} columns, its AIR declares {want}"
            )));
        }
        self.next += 1;
        Ok(())
    }

    fn finish(&self) -> Result<(), Error> {
        if self.next != self.widths.len() {
            return Err(Error::Prover(format!(
                "table {} of the rest was never laid out",
                self.next
            )));
        }
        Ok(())
    }

    /// Whether the only table still due is the one at `position`.
    fn only_due(&self, position: usize) -> bool {
        self.due.get(self.next..) == Some(&[position][..])
    }
}

/// The packer told, ahead of BITWISE (handed last), that only BITWISE is left
/// and what shape it has ([`close_before_bitwise`]): the rest's message after
/// which BITWISE is the only table due, and its shape; and whether the packer
/// closed its open group then.
#[derive(Default)]
pub(crate) struct CloseAhead {
    last: std::sync::OnceLock<(usize, (usize, usize))>,
    closed: std::sync::atomic::AtomicBool,
}

/// `LAMBDA_VM_FINISH_LATE_FIRST`: unset, empty or `0` (the default) starts
/// the sliding finish's tables in the order they are handed on; `1` starts
/// the tables of the families whose rows are known only once built (LT, MUL,
/// DVRM, BRANCH, BYTEWISE) first, so their heights, which the early
/// statement waits for, are told sooner. The same tables handed on in the
/// same order: the same groups and proof. Anything else refuses the prove.
const FINISH_LATE_FIRST_ENV: &str = "LAMBDA_VM_FINISH_LATE_FIRST";

/// Whether the finish starts the late families' tables first: `deviation`,
/// or [`FINISH_LATE_FIRST_ENV`].
fn finish_late_first(deviation: Option<bool>) -> Result<bool, Error> {
    match deviation {
        Some(on) => Ok(on),
        None => match cluster::tcp::setting(FINISH_LATE_FIRST_ENV)
            .as_deref()
            .map(str::trim)
        {
            None | Some("" | "0") => Ok(false),
            Some("1") => Ok(true),
            Some(v) => Err(Error::Prover(format!(
                "{FINISH_LATE_FIRST_ENV}={v}: 0 (the default: in hand-on order) or 1 (late families first)"
            ))),
        },
    }
}

/// The knob of [`close_before_bitwise`].
const CLOSE_BEFORE_BITWISE_ENV: &str = "LAMBDA_VM_CLOSE_BEFORE_BITWISE";

/// Whether the packer closes its open group as soon as BITWISE (handed last,
/// its shape known) is the only table left and would not fit it, rather than
/// when BITWISE arrives: a deviation's choice, else
/// `LAMBDA_VM_CLOSE_BEFORE_BITWISE` (off by default). The group would close at
/// BITWISE's arrival all the same, so the groups and the proof's bytes are the
/// same; the group's commit runs beside BITWISE's build instead of after it.
fn close_before_bitwise(deviation: Option<bool>) -> Result<bool, Error> {
    match deviation {
        Some(on) => Ok(on),
        None => {
            parse_close_before_bitwise(cluster::tcp::setting(CLOSE_BEFORE_BITWISE_ENV).as_deref())
        }
    }
}

/// `LAMBDA_VM_CLOSE_BEFORE_BITWISE`: unset, empty or `0` (the default) closes
/// at BITWISE's arrival; `1` closes ahead of it. Anything else refuses the
/// prove.
fn parse_close_before_bitwise(value: Option<&str>) -> Result<bool, Error> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(Error::Prover(format!(
            "{CLOSE_BEFORE_BITWISE_ENV}={v}: 0 (the default: at BITWISE's arrival) or 1 (ahead of it)"
        ))),
    }
}

/// Whether `open` and then `next` would take a group past `max_polys` under
/// `cap`: the rule [`Packer::place`] closes a group by.
fn past_budget(
    open: &[(usize, usize)],
    next: (usize, usize),
    cap: multilinear::whir_chain::StackVars,
    max_polys: usize,
) -> Result<bool, Error> {
    over_group_budget(&[open, &[next]].concat(), cap, max_polys)
}

fn over_group_budget(
    shapes: &[(usize, usize)],
    cap: multilinear::whir_chain::StackVars,
    max_polys: usize,
) -> Result<bool, Error> {
    Ok(stark::multilinear_table::global_layout(shapes, cap)
        .map_err(|e| Error::Prover(format!("{e:?}")))?
        .num_polys()
        > max_polys)
}

/// The full prepared run must fit before its first table is placed.
fn close_for_prepared(
    open: &[(usize, usize)],
    prepared: &[(usize, usize)],
    cap: multilinear::whir_chain::StackVars,
    max_polys: usize,
) -> Result<bool, Error> {
    if !over_group_budget(&[open, prepared].concat(), cap, max_polys)? {
        return Ok(false);
    }
    if over_group_budget(prepared, cap, max_polys)? {
        return Err(Error::Prover(
            "the prepared tables exceed one group's polynomial budget".into(),
        ));
    }
    Ok(true)
}

/// The rest's positions of KECCAK_RND's tables, the order the finish hands them
/// on in when it hands them first: their range among the chunked tables
/// ([`chunked_table_ranges`]), each checked to name a KECCAK_RND AIR.
fn keccak_rnd_positions(counts: &TableCounts, names: &[&str]) -> Result<Vec<usize>, Error> {
    let range = chunked_table_ranges(counts)
        .into_iter()
        .find(|(name, ..)| *name == "KECCAK_RND")
        .map(|(_, range, _)| range)
        .ok_or_else(|| Error::Prover("no KECCAK_RND range among the chunked tables".into()))?;
    for p in range.clone() {
        let name = names.get(p);
        if !name.is_some_and(|n| n.starts_with("KECCAK_RND")) {
            return Err(Error::Prover(format!(
                "KECCAK_RND goes first, but the rest's table {p} is {name:?}"
            )));
        }
    }
    Ok(range.collect())
}

/// A table before the run's AIR order exists: a streamed chunk, or a table of
/// the final build by its AIR index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
enum Key {
    Streamed(StreamTable, usize),
    Air(usize),
    /// The `j`-th LOCAL_BYTES table, which closes its group: index `N + j`,
    /// `N` the run's other tables.
    Local(usize),
}

/// The local pipeline lays tables out ahead of the packer. Replica handout
/// keeps the witness in its builder representation until ownership is known.
#[allow(clippy::large_enum_variant)] // Keep the local handout allocation-free.
enum HandoutTable<'a> {
    Ready(CommittedTable<'a, F, E>),
    Witness(Box<cluster::WitnessTable<'a>>),
}

impl<'a> From<CommittedTable<'a, F, E>> for HandoutTable<'a> {
    fn from(table: CommittedTable<'a, F, E>) -> Self {
        Self::Ready(table)
    }
}

impl<'a> HandoutTable<'a> {
    fn bytes(&self) -> usize {
        match self {
            Self::Ready(table) => memlog::table_bytes(table),
            Self::Witness(table) => table.bytes(),
        }
    }

    fn hash_streamed_witness(mut self, airs: &StreamAirs) -> Self {
        if airs.hash_witness
            && airs.trace_seed.is_some()
            && let Self::Witness(table) = &mut self
        {
            table.hash_at_layout();
        }
        self
    }

    fn put_into(
        self,
        ready: &mut Vec<CommittedTable<'a, F, E>>,
        witness: &mut Vec<cluster::WitnessTable<'a>>,
    ) {
        match self {
            Self::Ready(table) => ready.push(table),
            Self::Witness(table) => witness.push(*table),
        }
    }
}

/// A table of the final build, its place, shape and local sends.
type Placed<'a> = (usize, (usize, usize), HandoutTable<'a>, Option<LocalCounts>);

struct CommitAssignment<'a> {
    index: usize,
    tables: Vec<CommittedTable<'a, F, E>>,
    witness: Vec<cluster::WitnessTable<'a>>,
}

struct CommitAssignments<'r, 'a> {
    messages: std::iter::Enumerate<std::sync::mpsc::Iter<'r, CommitAssignment<'a>>>,
    invalid: bool,
}

impl<'r, 'a> From<&'r std::sync::mpsc::Receiver<CommitAssignment<'a>>>
    for CommitAssignments<'r, 'a>
{
    fn from(receiver: &'r std::sync::mpsc::Receiver<CommitAssignment<'a>>) -> Self {
        Self {
            messages: receiver.iter().enumerate(),
            invalid: false,
        }
    }
}

impl<'a> Iterator for CommitAssignments<'_, 'a> {
    type Item = Vec<CommittedTable<'a, F, E>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.invalid {
            return None;
        }
        let (expected, assignment) = self.messages.next()?;
        self.invalid = expected != assignment.index;
        (!self.invalid).then_some(assignment.tables)
    }
}

impl CommitAssignments<'_, '_> {
    fn finish<T>(self, result: Result<T, multilinear::Error>) -> Result<T, multilinear::Error> {
        if self.invalid {
            return Err(multilinear::Error::ClusterProtocol(
                "phase A assignment is out of order",
            ));
        }
        result
    }
}

/// Route-2 slot packing ([`ROUTE2_SLOT_GROUPS`]): the streamed slot machine and the tables it holds.
struct SlotBuf<'a> {
    run_airs: &'a std::sync::OnceLock<VmAirs>,
    stream: slot_plan::SlotStream,
    items: Vec<Option<SlotItem<'a>>>,
    /// Held tables not yet given to the machine, in arrival order: a rest
    /// table can arrive before the run's AIRs (and so its kind) are set.
    pending: Vec<usize>,
    /// When the last group the machine closed before the finish was sent.
    last_close: f64,
    /// Every group's class in send order (K: KECCAK_RND's own; the slot machine's C, W, E, F, P).
    classes: String,
    /// Slot groups sent so far (the machine's `closed` index of the next).
    sent: usize,
    /// The group-cap choice ([`Packer::slot_past_cap`]) was made (once the run's AIRs are set).
    decided: bool,
    /// The group-cap choice left the slot plan: every table but the page group's goes to the
    /// ordinary packing; the page group stays the slot plan's (its prepared roots the key's).
    ordinary: bool,
}

struct SlotItem<'a> {
    key: Key,
    shape: (usize, usize),
    table: HandoutTable<'a>,
    counts: Option<LocalCounts>,
    place: Option<usize>,
    bytes: usize,
}

/// Packs tables, in the order they come, into groups of at most `max_polys`
/// stacked polynomials, and sends each group to phase A as it closes. With
/// [`Self::own`], KECCAK_RND's streamed chunks are packed apart, in groups of
/// their own ([`OwnGroups`]).
struct Packer<'a, 'p> {
    open: Vec<CommittedTable<'a, F, E>>,
    witness: Vec<cluster::WitnessTable<'a>>,
    open_shapes: Vec<(usize, usize)>,
    open_keys: Vec<Key>,
    group_keys: Vec<Vec<Key>>,
    out: std::sync::mpsc::SyncSender<CommitAssignment<'a>>,
    cap: multilinear::whir_chain::StackVars,
    max_polys: usize,
    /// The most groups the statement may declare: the group past it is
    /// refused as it closes.
    max_groups: usize,
    /// The prove's clock, when each group closed, and the seconds spent
    /// waiting for phase A to take one.
    start: Instant,
    closed_at: Vec<f64>,
    blocked: f64,
    replicated: bool,
    range: Option<RangePack<'a, 'p>>,
    /// A memory log, and the open group's bytes in it.
    ledger: Option<&'p memlog::Ledger>,
    open_bytes: usize,
    /// KECCAK_RND's streamed chunks' own open group, when they are packed
    /// apart (`None`: packed with the others).
    own: Option<OwnGroups<'a, 'p>>,
    /// Told ahead of BITWISE ([`close_before_bitwise`]).
    close_ahead: Option<std::sync::Arc<CloseAhead>>,
    /// Under local lookups: each group with a local sender closes with its
    /// LOCAL_BYTES table, over the group's counts.
    local: Option<LocalPack<'a>>,
    /// Route 2: the slot packing's held tables ([`ROUTE2_SLOT_GROUPS`]).
    slot: Option<SlotBuf<'a>>,
    /// Route 2: each group's commit-time label, set as it is sent.
    labels: Option<PackLabels<'a>>,
}

/// Route 2's commit-time labels ([`slot_plan::Labeler`]): a group's class is
/// [`slot_plan::class_of`] over its tables, the function the verifier runs
/// over the statement's groups.
struct PackLabels<'a> {
    run_airs: &'a std::sync::OnceLock<VmAirs>,
    labeler: slot_plan::Labeler,
    /// Route 2 on the pair: this range's owner's labeler (class, owner, rank), in place of
    /// [`Self::labeler`].
    owned: Option<slot_plan::OwnedLabeler>,
    table: multilinear_block::GroupLabels,
    /// A test's fault ([`Deviations::class_label_fault`]), until it fires.
    fault: bool,
    /// A test's close order ([`Deviations::hold_class`]): this class's
    /// groups held back to the finish, and the groups held.
    hold: Option<char>,
    held: Vec<HeldGroup<'a>>,
    /// Route 2 pair: the class of the slot group about to be sent, from its items' kinds and shapes
    /// (a group of made and witness tables together, which [`Self::class_of`] reads one or the
    /// other of).
    item_class: Option<char>,
}

/// A group held back by [`PackLabels::hold`]: [`Packer::send`]'s arguments.
struct HeldGroup<'a> {
    tables: Vec<CommittedTable<'a, F, E>>,
    witness: Vec<cluster::WitnessTable<'a>>,
    keys: Vec<Key>,
    bytes: usize,
    places: Option<Vec<Option<usize>>>,
}

impl PackLabels<'_> {
    /// A group's class ([`slot_plan::class_of`]): its tables' kinds and log
    /// heights, and its stack's polynomials under `cap`, as phase A lays it out.
    fn class_of(
        &self,
        keys: &[Key],
        tables: &[CommittedTable<'_, F, E>],
        witness: &[cluster::WitnessTable<'_>],
        cap: multilinear::whir_chain::StackVars,
    ) -> Option<char> {
        // A group of witness tables (a range's, a replica's): their AIR names and shapes.
        if tables.is_empty() && !witness.is_empty() {
            type KindsShapes = (Vec<(String, usize)>, Vec<(usize, usize)>);
            let (kinds, shapes): KindsShapes = witness
                .iter()
                .map(|w| {
                    let (name, shape) = w.air_shape();
                    ((slot_plan::kind_of(name), shape.1), shape)
                })
                .unzip();
            let polys = stark::multilinear_table::global_layout(&shapes, cap)
                .ok()?
                .num_polys();
            return slot_plan::class_of(&kinds, polys);
        }
        if !witness.is_empty() || keys.len() != tables.len() {
            return None;
        }
        let kinds = keys
            .iter()
            .zip(tables)
            .map(|(key, table)| {
                let kind = match *key {
                    Key::Streamed(t, _) => stream_base(t).to_string(),
                    Key::Air(i) => slot_plan::kind_of(self.run_airs.get()?.air_refs()[i].name()),
                    Key::Local(_) => "LOCAL_BYTES".to_string(),
                };
                Some((kind, table.num_vars()))
            })
            .collect::<Option<Vec<_>>>()?;
        let shapes: Vec<(usize, usize)> = tables
            .iter()
            .map(|t| (t.num_committed_columns(), t.num_vars()))
            .collect();
        let polys = stark::multilinear_table::global_layout(&shapes, cap)
            .ok()?
            .num_polys();
        slot_plan::class_of(&kinds, polys)
    }
}

struct RangePack<'a, 'p> {
    job: &'p cluster::range::Job<'p>,
    globals: Vec<(Key, (usize, usize), HandoutTable<'a>)>,
    prepared: Option<PreparedRun>,
}

/// The AIR index at which to reserve room, and the main shapes of the full run.
#[derive(Clone)]
struct PreparedRun {
    first: usize,
    shapes: Vec<(usize, usize)>,
}

/// The packer's local lookups ([`BlockFormat::local_lookups`]): the open
/// groups' counts and the LOCAL_BYTES tables made so far.
struct LocalPack<'a> {
    air: AirRef<'a>,
    /// A test's wrong tables ([`Deviations::local_bytes`]).
    fault: LocalBytesFault,
    /// The main open group's counts, and KECCAK_RND's own open group's.
    open: Option<LocalCounts>,
    own: Option<LocalCounts>,
    /// LOCAL_BYTES tables made: the next one's `j`.
    made: usize,
    /// Where each LOCAL_BYTES table sits in phase A's order of tables (the
    /// groups' tables one after another, as they are sent), for live
    /// regeneration ([`LocalPlaces`]).
    places: LocalPlaces,
}

/// Where the LOCAL_BYTES tables sit in phase A's order of tables: the groups'
/// tables one after another, as the packer sends them. A LOCAL_BYTES table's
/// block index is `N + j`, after every other table, while in phase A it is the
/// last table of its group; so a table's place in phase A is its block index
/// plus the LOCAL_BYTES tables sent before it. Live regeneration names a table
/// it drops by its block index ([`block_index_of`]).
#[derive(Clone, Default)]
pub(crate) struct LocalPlaces(std::sync::Arc<std::sync::Mutex<Vec<usize>>>);

impl LocalPlaces {
    /// A LOCAL_BYTES table sent at `place` in phase A's order.
    pub(crate) fn push(&self, place: usize) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(place);
    }

    /// The block index of the table at `place` in phase A's order, or `None`
    /// for a LOCAL_BYTES table (no regenerator builds one again).
    pub(crate) fn block_index_of(&self, place: usize) -> Option<usize> {
        let places = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if places.contains(&place) {
            return None;
        }
        Some(place - places.iter().filter(|&&q| q < place).count())
    }
}

impl LocalPack<'_> {
    /// `counts` added to an open group's (`own`: KECCAK_RND's own).
    fn add(&mut self, own: bool, counts: LocalCounts) -> Result<(), Error> {
        let slot = if own { &mut self.own } else { &mut self.open };
        match slot {
            Some(sum) => sum.add(&counts).map_err(Error::Prover),
            None => {
                *slot = Some(counts);
                Ok(())
            }
        }
    }
}

/// KECCAK_RND's streamed chunks packed apart from the other streamed chunks
/// ([`own_keccak_rnd_groups`]): its open group, the hand-out place of each
/// table of either open group, and the regeneration recorder told each closed
/// group's places, since the groups then close out of hand-out order.
struct OwnGroups<'a, 'p> {
    open: Vec<CommittedTable<'a, F, E>>,
    witness: Vec<cluster::WitnessTable<'a>>,
    shapes: Vec<(usize, usize)>,
    keys: Vec<Key>,
    places: Vec<Option<usize>>,
    /// Route 2, the pair's prefix range: each open table's local counts, so a short last K
    /// group can go to the finish class table by table ([`Packer::end_own`]).
    each: Option<Vec<Option<LocalCounts>>>,
    bytes: usize,
    /// The other open group's tables' hand-out places.
    main_places: Vec<Option<usize>>,
    /// The streamed chunks placed so far: the next one's hand-out place.
    placed: usize,
    recorder: Option<&'p regen::Recorder>,
}

impl<'a> Packer<'a, '_> {
    fn reserve_prepared(&mut self, prepared: PreparedRun) -> Result<(), Error> {
        if self.slot.is_some() {
            // The page group holds every prepared table.
            return Ok(());
        }
        if let Some(range) = &mut self.range {
            range.prepared = Some(prepared);
        } else if close_for_prepared(
            &self.open_shapes,
            &prepared.shapes,
            self.cap,
            self.max_polys,
        )? {
            if self.own.as_ref().is_some_and(|own| !own.keys.is_empty()) {
                self.close_own()?;
            }
            self.open_shapes.clear();
            self.close()?;
        }
        Ok(())
    }

    /// A group closes, and goes to the card, when the next table would take
    /// it past its polynomial budget. Under [`Self::own`] a KECCAK_RND chunk
    /// joins its own open group, which closes by the same rule, and is closed
    /// as it stands before the rest's first table.
    fn place(
        &mut self,
        key: Key,
        shape: (usize, usize),
        table: impl Into<HandoutTable<'a>>,
        counts: Option<LocalCounts>,
    ) -> Result<(), Error> {
        let table = table.into();
        if let Some(range) = &mut self.range
            && let HandoutTable::Witness(witness) = &table
            && witness.is_global()
        {
            range.globals.push((key, shape, table));
            return Ok(());
        }
        if counts.is_some() && self.local.is_none() {
            return Err(Error::Prover(
                "a local sender outside the format's local lookups".into(),
            ));
        }
        let place = self.own.as_mut().and_then(|own| match key {
            Key::Streamed(..) => {
                own.placed += 1;
                Some(own.placed - 1)
            }
            Key::Air(_) | Key::Local(_) => None,
        });
        if let Some(own) = self.own.as_mut() {
            if let Key::Streamed(StreamTable::KeccakRnd, _) = key {
                own.shapes.push(shape);
                let polys = stark::multilinear_table::global_layout(&own.shapes, self.cap)
                    .map_err(|e| Error::Prover(format!("{e:?}")))?
                    .num_polys();
                if polys > self.max_polys && !own.keys.is_empty() {
                    self.close_own()?;
                }
                let own = self.own.as_mut().expect("packed apart");
                if own.shapes.is_empty() {
                    own.shapes.push(shape);
                }
                let bytes = self.ledger.map_or(0, |ledger| {
                    let bytes = table.bytes();
                    ledger
                        .open
                        .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                    bytes
                });
                own.bytes += bytes;
                if let Some(each) = own.each.as_mut() {
                    each.push(counts.clone());
                }
                // Its counts join the group it joins (after any close above).
                if let (Some(counts), Some(local)) = (counts, self.local.as_mut()) {
                    local.add(true, counts)?;
                }
                let own = self.own.as_mut().expect("packed apart");
                table.put_into(&mut own.open, &mut own.witness);
                own.keys.push(key);
                own.places.push(place);
                return Ok(());
            }
            // The rest begins: KECCAK_RND's open group goes first, so every
            // streamed chunk is committed before the rest's first table.
            if matches!(key, Key::Air(_)) && !own.keys.is_empty() {
                self.end_own()?;
            }
        }
        if self.slot.is_some() {
            let bytes = self.ledger.map_or(0, |ledger| {
                let bytes = table.bytes();
                if let Key::Air(_) = key {
                    ledger
                        .rest_laid
                        .fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
                }
                ledger
                    .open
                    .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                bytes
            });
            let item = SlotItem {
                key,
                shape,
                table,
                counts,
                place,
                bytes,
            };
            let slot = self.slot.as_mut().expect("slot packing");
            let id = slot.items.len();
            slot.items.push(Some(item));
            slot.pending.push(id);
            self.drain_slots(false)?;
            return Ok(());
        }
        self.place_main(key, shape, table, counts, place, None)
    }

    /// The ordinary packing's placement: the main open group, closed when `shape` would take it
    /// past its budget. `held`: the table's bytes, already in the ledger (a slot item the
    /// group-cap choice hands back, [`Self::leave_slots`]).
    fn place_main(
        &mut self,
        key: Key,
        shape: (usize, usize),
        table: HandoutTable<'a>,
        counts: Option<LocalCounts>,
        place: Option<usize>,
        held: Option<usize>,
    ) -> Result<(), Error> {
        self.open_shapes.push(shape);
        let polys = stark::multilinear_table::global_layout(&self.open_shapes, self.cap)
            .map_err(|e| Error::Prover(format!("{e:?}")))?
            .num_polys();
        if polys > self.max_polys && !self.open_keys.is_empty() {
            self.open_shapes.clear();
            self.open_shapes.push(shape);
            self.close()?;
        }
        if let Some(bytes) = held {
            self.open_bytes += bytes;
        } else if let Some(ledger) = self.ledger {
            let bytes = table.bytes();
            // A table of the run's AIR order comes from the rest's layout.
            if let Key::Air(_) = key {
                ledger
                    .rest_laid
                    .fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
            }
            ledger
                .open
                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            self.open_bytes += bytes;
        }
        // Its counts join the group it joins (after any close above).
        if let (Some(counts), Some(local)) = (counts, self.local.as_mut()) {
            local.add(false, counts)?;
        }
        table.put_into(&mut self.open, &mut self.witness);
        self.open_keys.push(key);
        if let Some(own) = self.own.as_mut() {
            own.main_places.push(place);
        }
        Ok(())
    }

    /// After the rest's message `k`: when the packer was told that only
    /// BITWISE follows it and BITWISE's shape would take the open group past
    /// its budget, the group closes now, as it would at BITWISE's arrival.
    fn close_ahead_of_bitwise(&mut self, k: usize) -> Result<(), Error> {
        let Some(ahead) = self.close_ahead.clone() else {
            return Ok(());
        };
        let Some(&(after, shape)) = ahead.last.get() else {
            return Ok(());
        };
        if after != k || self.open_keys.is_empty() {
            return Ok(());
        }
        if past_budget(&self.open_shapes, shape, self.cap, self.max_polys)? {
            eprintln!(
                "BLOCK PACKER: the open group ({} tables) closed before BITWISE, which would not fit it",
                self.open_keys.len()
            );
            self.open_shapes.clear();
            self.close()?;
            ahead
                .closed
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), Error> {
        let mut tables = std::mem::take(&mut self.open);
        let mut witness = std::mem::take(&mut self.witness);
        let mut keys = std::mem::take(&mut self.open_keys);
        let mut bytes = std::mem::take(&mut self.open_bytes);
        let mut places = self
            .own
            .as_mut()
            .map(|own| std::mem::take(&mut own.main_places));
        let counts = self.local.as_mut().and_then(|local| local.open.take());
        self.close_local(
            counts,
            &mut tables,
            &mut witness,
            &mut keys,
            &mut bytes,
            places.as_mut(),
        )?;
        self.send(tables, witness, keys, bytes, places)
    }

    /// A group with a local sender closed with its LOCAL_BYTES table over
    /// `counts`, its last table (key [`Key::Local`]); nothing without counts.
    #[allow(clippy::too_many_arguments)]
    fn close_local(
        &mut self,
        counts: Option<LocalCounts>,
        tables: &mut Vec<CommittedTable<'a, F, E>>,
        witness: &mut Vec<cluster::WitnessTable<'a>>,
        keys: &mut Vec<Key>,
        bytes: &mut usize,
        places: Option<&mut Vec<Option<usize>>>,
    ) -> Result<(), Error> {
        let (Some(counts), Some(local)) = (counts, self.local.as_mut()) else {
            return Ok(());
        };
        let shape = (local_bytes::cols::NUM_COLUMNS, local_bytes::LOG_ROWS);
        let table = if self.replicated {
            cluster::WitnessTable::local(local.made, local.air, shape, counts, local.fault)
        } else {
            let (mut trace, check) = local_trace(counts, local.fault)?;
            table_of_checked(local.air, &mut trace, shape, true, check)?.into()
        };
        if let Some(ledger) = self.ledger {
            let b = table.bytes();
            ledger
                .open
                .fetch_add(b, std::sync::atomic::Ordering::Relaxed);
            *bytes += b;
        }
        table.put_into(tables, witness);
        keys.push(Key::Local(local.made));
        local.made += 1;
        if let Some(places) = places {
            places.push(None);
        }
        Ok(())
    }

    /// KECCAK_RND's own open group, closed and sent.
    fn close_own(&mut self) -> Result<(), Error> {
        if let Some(slot) = self.slot.as_mut() {
            slot.classes.push('K');
        }
        let Some(own) = self.own.as_mut() else {
            return Ok(());
        };
        let mut tables = std::mem::take(&mut own.open);
        let mut witness = std::mem::take(&mut own.witness);
        let mut keys = std::mem::take(&mut own.keys);
        let mut bytes = std::mem::take(&mut own.bytes);
        let mut places = std::mem::take(&mut own.places);
        own.shapes.clear();
        if let Some(each) = own.each.as_mut() {
            each.clear();
        }
        let counts = self.local.as_mut().and_then(|local| local.own.take());
        self.close_local(
            counts,
            &mut tables,
            &mut witness,
            &mut keys,
            &mut bytes,
            Some(&mut places),
        )?;
        self.send(tables, witness, keys, bytes, Some(places))
    }

    /// KECCAK_RND's open group at the end of its stream: closed as a K group, except on the
    /// pair's prefix range (route 2), where a short one (fewer than a full K group's tables)
    /// goes to the slot machine table by table, so its tables land in finish (F) groups: only the
    /// block's last K group by position may be short, and that is the terminal range's.
    fn end_own(&mut self) -> Result<(), Error> {
        let short = self.own.as_ref().is_some_and(|own| {
            own.each.is_some() && own.keys.len() < slot_plan::FULL[0].1 && !own.keys.is_empty()
        });
        if !short || self.slot.is_none() {
            return self.close_own();
        }
        let own = self.own.as_mut().expect("packed apart");
        if !own.open.is_empty() {
            return Err(Error::Prover(
                "route 2 pair: a prefix range's KECCAK_RND group holds host tables".into(),
            ));
        }
        let witness = std::mem::take(&mut own.witness);
        let keys = std::mem::take(&mut own.keys);
        let places = std::mem::take(&mut own.places);
        let shapes = std::mem::take(&mut own.shapes);
        let each = own.each.as_mut().map(std::mem::take).unwrap_or_default();
        let mut bytes = std::mem::take(&mut own.bytes);
        // The summed counts are replaced by each table's own, carried by its slot item.
        if let Some(local) = self.local.as_mut() {
            local.own = None;
        }
        if witness.len() != keys.len() || each.len() != keys.len() || shapes.len() != keys.len() {
            return Err(Error::Prover(
                "route 2 pair: a prefix range's KECCAK_RND group out of step".into(),
            ));
        }
        let slot = self.slot.as_mut().expect("slot packing");
        for ((((table, key), place), shape), counts) in witness
            .into_iter()
            .zip(keys)
            .zip(places)
            .zip(shapes)
            .zip(each)
        {
            let id = slot.items.len();
            slot.items.push(Some(SlotItem {
                key,
                shape,
                table: HandoutTable::Witness(Box::new(table)),
                counts,
                place,
                bytes: std::mem::take(&mut bytes),
            }));
            slot.pending.push(id);
        }
        self.drain_slots(false)
    }

    /// One group to phase A: its tables, keys and ledger bytes, and under
    /// [`Self::own`] each table's hand-out place, told to the recorder before
    /// phase A can take the group.
    fn send(
        &mut self,
        tables: Vec<CommittedTable<'a, F, E>>,
        witness: Vec<cluster::WitnessTable<'a>>,
        keys: Vec<Key>,
        bytes: usize,
        places: Option<Vec<Option<usize>>>,
    ) -> Result<(), Error> {
        // Route 2: the group's class, from its tables; a test's held class
        // waits for the finish.
        let class = self.labels.as_mut().and_then(|labels| {
            let item_class = labels.item_class.take();
            labels
                .class_of(&keys, &tables, &witness, self.cap)
                .or(item_class)
        });
        if let Some(labels) = self.labels.as_mut()
            && class.is_some()
            && class == labels.hold
        {
            labels.held.push(HeldGroup {
                tables,
                witness,
                keys,
                bytes,
                places,
            });
            return Ok(());
        }
        // As its groups close the prover knows only how far the block got, not
        // its total: the refusal says so, so the index is not read as a count.
        let reached = self.group_keys.len() + 1;
        if reached > self.max_groups {
            return Err(Error::InvalidTableCounts(format!(
                "a block takes at most {} groups; this one reached {reached} as its groups close",
                self.max_groups
            )));
        }
        if let Some(ledger) = self.ledger {
            use std::sync::atomic::Ordering::Relaxed;
            ledger.open.fetch_sub(bytes, Relaxed);
            ledger.sent.fetch_add(bytes, Relaxed);
        }
        if let (Some(places), Some(recorder)) =
            (places, self.own.as_ref().and_then(|own| own.recorder))
        {
            recorder.committed(&places);
        }
        if let Some(local) = &self.local {
            let first: usize = self.group_keys.iter().map(Vec::len).sum();
            for (k, key) in keys.iter().enumerate() {
                if matches!(key, Key::Local(_)) {
                    local.places.push(first + k);
                }
            }
        }
        if let Some(labels) = self.labels.as_mut() {
            let class = match class {
                Some(c) if labels.fault => {
                    labels.fault = false;
                    let k = slot_plan::CLASS_ORDER.iter().position(|&k| k == c);
                    k.map(|k| slot_plan::CLASS_ORDER[(k + 1) % slot_plan::CLASS_ORDER.len()])
                }
                class => class,
            };
            let label = match labels.owned.as_mut() {
                Some(owned) => owned
                    .label(class)
                    .inspect_err(|_| {
                        eprintln!(
                            "ROUTE2 PAIR UNCLASSED group {}: {} made, {} witness, keys {keys:?}",
                            reached - 1,
                            tables.len(),
                            witness.len()
                        )
                    })
                    .map_err(Error::Prover)?,
                None => labels.labeler.label(class),
            };
            labels.table.set(reached - 1, label);
        }
        self.group_keys.push(keys);
        self.closed_at.push(self.start.elapsed().as_secs_f64());
        let t = Instant::now();
        let sent = self
            .out
            .send(CommitAssignment {
                index: reached - 1,
                tables,
                witness,
            })
            .map_err(|_| Error::Prover("phase A stopped".into()));
        self.blocked += t.elapsed().as_secs_f64();
        sent
    }

    fn seal_range_stream(&mut self) -> Result<(), Error> {
        let Some(job) = self.range.as_ref().map(|range| range.job) else {
            return Ok(());
        };
        if self.own.as_ref().is_some_and(|own| !own.keys.is_empty()) {
            self.end_own()?;
        }
        if !self.open_keys.is_empty() {
            self.open_shapes.clear();
            self.close()?;
        }
        if let Some(worker) = job.worker {
            worker.stream_closed(self.group_keys.len())?;
            job.clock.mark("stream-closed-sent");
        }
        Ok(())
    }

    /// Route 2: one slot group to phase A, its local counts summed into its
    /// LOCAL_BYTES closer.
    fn send_slot_group(&mut self, items: Vec<SlotItem<'a>>) -> Result<(), Error> {
        // Route 2 pair: the group's class from its items (and the LOCAL_BYTES closer the counts
        // add), whatever mix of made and witness tables they are.
        if let (Some(labels), Some(slot)) = (self.labels.as_mut(), self.slot.as_ref()) {
            let mut kinds = Vec::with_capacity(items.len() + 1);
            let mut shapes = Vec::with_capacity(items.len() + 1);
            let mut known = true;
            for item in &items {
                let kind = match item.key {
                    Key::Streamed(t, _) => Some(stream_base(t).to_string()),
                    Key::Air(i) => slot
                        .run_airs
                        .get()
                        .map(|airs| slot_plan::kind_of(airs.air_refs()[i].name())),
                    Key::Local(_) => Some("LOCAL_BYTES".to_string()),
                };
                let Some(kind) = kind else {
                    known = false;
                    break;
                };
                kinds.push((kind, item.shape.1));
                shapes.push(item.shape);
            }
            if items.iter().any(|item| item.counts.is_some()) && self.local.is_some() {
                kinds.push(("LOCAL_BYTES".to_string(), local_bytes::LOG_ROWS));
                shapes.push((local_bytes::cols::NUM_COLUMNS, local_bytes::LOG_ROWS));
            }
            labels.item_class = known
                .then(|| stark::multilinear_table::global_layout(&shapes, self.cap).ok())
                .flatten()
                .and_then(|layout| slot_plan::class_of(&kinds, layout.num_polys()));
        }
        let mut tables = Vec::new();
        let mut witness = Vec::new();
        let mut keys = Vec::new();
        let mut bytes = 0usize;
        let mut places = Vec::new();
        let mut counts: Option<LocalCounts> = None;
        for item in items {
            if let Some(c) = item.counts {
                match &mut counts {
                    Some(sum) => sum.add(&c).map_err(Error::Prover)?,
                    None => counts = Some(c),
                }
            }
            item.table.put_into(&mut tables, &mut witness);
            keys.push(item.key);
            bytes += item.bytes;
            places.push(item.place);
        }
        self.close_local(
            counts,
            &mut tables,
            &mut witness,
            &mut keys,
            &mut bytes,
            Some(&mut places),
        )?;
        let places = self.own.is_some().then_some(places);
        self.send(tables, witness, keys, bytes, places)
    }

    /// Route 2: the pending held tables given to the slot machine in arrival
    /// order, once each one's kind is known (a rest table's needs the run's
    /// AIRs); the groups that close are sent. `finish`: every kind must be known.
    fn drain_slots(&mut self, finish: bool) -> Result<(), Error> {
        if self.slot_past_cap() {
            self.leave_slots();
        }
        loop {
            let slot = self.slot.as_mut().expect("slot packing");
            let Some(&id) = slot.pending.first() else {
                return Ok(());
            };
            let item = slot.items[id].as_ref().expect("a pending table is held");
            let (key, shape) = (item.key, item.shape);
            let kind = match key {
                Key::Streamed(table, _) => stream_base(table).to_string(),
                Key::Air(i) => match slot.run_airs.get() {
                    Some(airs) => slot_plan::kind_of(airs.air_refs()[i].name()),
                    None if finish => {
                        return Err(Error::Prover(
                            "slot packing: the run's AIRs are not set at the finish".into(),
                        ));
                    }
                    None => return Ok(()),
                },
                Key::Local(_) => "LOCAL_BYTES".to_string(),
            };
            slot.pending.remove(0);
            if slot.ordinary && !slot_plan::is_page_or_fixed(&kind) {
                let item = slot.items[id].take().expect("a pending table is held");
                self.place_main(
                    item.key,
                    item.shape,
                    item.table,
                    item.counts,
                    item.place,
                    Some(item.bytes),
                )?;
                continue;
            }
            let streamed = matches!(key, Key::Streamed(..));
            let closed = slot.stream.place(id, &kind, shape, streamed);
            let any = !closed.is_empty();
            for group in closed {
                self.send_slot_ids(&group)?;
            }
            if any {
                let at = self.start.elapsed().as_secs_f64();
                self.slot.as_mut().expect("slot packing").last_close = at;
            }
        }
    }

    /// Route 2's group-cap choice, made once, when the run's AIRs (one per table) are set: whether
    /// the slot plan must pass [`BLOCK_MAX_GROUPS`]. A lower bound on its finish groups: a finish
    /// kind with `c` slots a group needs `ceil(n / c)` groups for its `n` tables. The groups sent
    /// so far, that bound and the page group past the cap: the rest leaves the slot plan.
    fn slot_past_cap(&mut self) -> bool {
        let sent = self.group_keys.len();
        let max = self.max_groups;
        let Some(slot) = self.slot.as_mut() else {
            return false;
        };
        if slot.decided {
            return false;
        }
        let run_airs = slot.run_airs;
        let Some(airs) = run_airs.get() else {
            return false;
        };
        slot.decided = true;
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for air in airs.air_refs() {
            *counts.entry(slot_plan::kind_of(air.name())).or_default() += 1;
        }
        let (bound, kind) = slot_plan::finish_groups_floor(&counts);
        let past = sent + bound + 1 > max;
        if past {
            eprintln!(
                "ROUTE2 SLOT FALLBACK: up front · {sent} groups sent, {kind} alone needs {bound} \
                 finish groups, past the cap of {max} · the rest packed the ordinary way"
            );
        }
        past
    }

    /// The rest leaves the slot plan ([`Self::slot_past_cap`]): a fresh slot machine that only
    /// the page and once-a-block tables reach (its page group, cut at the finish as the slot
    /// plan's), and every held table, in arrival order, given again to [`Self::drain_slots`],
    /// which sends the others to the ordinary packing.
    fn leave_slots(&mut self) {
        let cap = self.cap.get();
        let maxp = self.max_polys;
        let Some(slot) = self.slot.as_mut() else {
            return;
        };
        slot.ordinary = true;
        slot.stream = slot_plan::SlotStream::new(cap, maxp);
        slot.sent = 0;
        slot.pending = (0..slot.items.len())
            .filter(|&id| slot.items[id].is_some())
            .collect();
    }

    /// Route 2: the slot groups of `ids` (the slot machine's handles), taken
    /// out of the held tables and sent.
    fn send_slot_ids(&mut self, ids: &[usize]) -> Result<(), Error> {
        let slot = self.slot.as_mut().expect("slot packing");
        let class = slot.stream.closed.get(slot.sent).map_or('?', |c| c.0);
        slot.sent += 1;
        slot.classes.push(class);
        let group: Vec<SlotItem<'a>> = ids
            .iter()
            .map(|&id| slot.items[id].take().expect("a held table sent once"))
            .collect();
        self.send_slot_group(group)
    }

    /// Route 2: the finish's groups (leftover CPU, the open tail groups, the
    /// page group), sent.
    fn flush_slots(&mut self) -> Result<(), Error> {
        if self.slot.is_none() {
            return Ok(());
        }
        self.drain_slots(true)?;
        let slot = self.slot.as_mut().expect("slot packing");
        let at = self.start.elapsed().as_secs_f64();
        let open_at_last = slot.stream.open_groups();
        let closed = slot.stream.finish();
        let sizes: Vec<usize> = closed.iter().map(Vec::len).collect();
        for group in &closed {
            self.send_slot_ids(group)?;
        }
        let (report, last_close, classes) = self
            .slot
            .as_ref()
            .map(|slot| (slot.stream.report(), slot.last_close, slot.classes.clone()))
            .unwrap_or_default();
        let keccak_groups = classes.chars().filter(|&c| c == 'K').count();
        eprintln!(
            "ROUTE2 SLOT PACKER: flush at {at:.3}s, {open_at_last} tail groups open at the last arrival, {} groups at the finish {sizes:?}, sent by {:.3}s, {} groups in all · K {keccak_groups} · {report} · last streamed close {last_close:.3}s",
            closed.len(),
            self.start.elapsed().as_secs_f64(),
            self.group_keys.len(),
        );
        eprintln!("ROUTE2 GROUP CLASSES: {classes}");
        self.slot = None;
        Ok(())
    }

    /// Sends the last groups (KECCAK_RND's own first, if any is open); hands
    /// back every group's tables, when each closed and the seconds spent
    /// waiting on phase A.
    fn finish(mut self) -> Result<Packed, Error> {
        if self.own.as_ref().is_some_and(|own| !own.keys.is_empty()) {
            self.end_own()?;
        }
        if !self.open_keys.is_empty() {
            self.close()?;
        }
        // Route 2 pair, the terminal range: the once-a-block tables join the slot machine's page
        // group (class P, last); a prefix range's go out after its groups as today (its counts
        // are sent, the tables drained, `cluster::range::Built::describe`).
        let pair_terminal = self
            .labels
            .as_ref()
            .and_then(|l| l.owned.as_ref())
            .is_some()
            && self.slot.is_some()
            && self.range.as_ref().is_some_and(|r| r.job.terminal());
        if pair_terminal && let Some(range) = self.range.take() {
            for (key, shape, table) in range.globals {
                self.place(key, shape, table, None)?;
            }
        }
        self.flush_slots()?;
        // A test's held class goes last, in its close order.
        if let Some(labels) = self.labels.as_mut() {
            labels.hold = None;
            for held in std::mem::take(&mut labels.held) {
                self.send(
                    held.tables,
                    held.witness,
                    held.keys,
                    held.bytes,
                    held.places,
                )?;
            }
        }
        if let Some(range) = self.range.take() {
            self.open_shapes.clear();
            let mut prepared = range.prepared;
            for (key, shape, table) in range.globals {
                if prepared
                    .as_ref()
                    .is_some_and(|run| key == Key::Air(run.first))
                {
                    self.reserve_prepared(prepared.take().expect("the prepared run begins"))?;
                }
                self.place(key, shape, table, None)?;
            }
            if !self.open_keys.is_empty() {
                self.close()?;
            }
        }
        // Measurement (route-2 gate A): when the groups closed, on the prove's clock.
        eprintln!(
            "BLOCK PACKER GROUPS: {} groups · first closed at {:.3}s · last closed at {:.3}s · packer waited on phase A {:.3}s",
            self.closed_at.len(),
            self.closed_at.first().copied().unwrap_or(0.0),
            self.closed_at.last().copied().unwrap_or(0.0),
            self.blocked
        );
        Ok((self.group_keys, self.closed_at, self.blocked))
    }
}

fn local_trace(
    mut counts: LocalCounts,
    fault: LocalBytesFault,
) -> Result<(TraceTable<F, E>, bool), Error> {
    let trace = match fault {
        LocalBytesFault::None => counts.trace(),
        LocalBytesFault::OneMoreReceived => {
            counts.are_bytes[local_bytes::row_of(1, 2)] += 1;
            counts.trace()
        }
        LocalBytesFault::WrongUnusedXor => {
            let row = counts.xor.iter().position(|&m| m == 0).ok_or_else(|| {
                Error::Prover("every LOCAL_BYTES row is an XOR lookup's".to_string())
            })?;
            let mut columns = local_bytes::preprocessed_columns();
            columns[local_bytes::cols::XOR][row] += FieldElement::<F>::one();
            for column in [&counts.are_bytes, &counts.and, &counts.xor] {
                columns.push(
                    column
                        .iter()
                        .map(|&m| FieldElement::<F>::from(u64::from(m)))
                        .collect(),
                );
            }
            stark::trace::TraceTable::from_columns_main(columns, 1)
        }
    };

    // The injected bad fixed column is checked by the verifier.
    Ok((trace, fault != LocalBytesFault::WrongUnusedXor))
}

/// Every group's tables, when each group closed, and the seconds the packer
/// waited on phase A ([`Packer::finish`]).
type Packed = (Vec<Vec<Key>>, Vec<f64>, f64);

/// The packer's grouping decisions alone ([`Packer::place`],
/// [`Packer::finish`]): which group each table joins, from the tables'
/// keys, shapes and local sends in the order they reach the packer, without
/// the tables. The early statement replays the run through it
/// ([`early_statement`]); the final statement is the packer's own, and the two
/// are compared field by field before the early one is used.
#[derive(Clone)]
struct PackPlan {
    cap: multilinear::whir_chain::StackVars,
    max_polys: usize,
    max_groups: usize,
    /// The format's local lookups: a group with a local sender closes with
    /// its LOCAL_BYTES table.
    local: bool,
    open_shapes: Vec<(usize, usize)>,
    open_keys: Vec<Key>,
    open_local: bool,
    /// KECCAK_RND's streamed chunks packed apart ([`OwnGroups`]).
    own: Option<OwnPlan>,
    group_keys: Vec<Vec<Key>>,
    /// LOCAL_BYTES tables made: the next one's `j`.
    locals: usize,
    /// Route 2: the packer's slot machine replayed, and each held table's key and local send.
    slot: Option<(slot_plan::SlotStream, Vec<(Key, bool)>)>,
}

/// [`PackPlan`]'s KECCAK_RND own open group.
#[derive(Clone, Default)]
struct OwnPlan {
    shapes: Vec<(usize, usize)>,
    keys: Vec<Key>,
    local: bool,
}

impl PackPlan {
    fn new(
        cap: multilinear::whir_chain::StackVars,
        max_polys: usize,
        max_groups: usize,
        local: bool,
        own: bool,
    ) -> Self {
        Self {
            cap,
            max_polys,
            max_groups,
            local,
            open_shapes: Vec::new(),
            open_keys: Vec::new(),
            open_local: false,
            own: own.then(OwnPlan::default),
            group_keys: Vec::new(),
            locals: 0,
            slot: None,
        }
    }

    /// Route 2: replay the packer's slot machine ([`ROUTE2_SLOT_GROUPS`]).
    fn with_slot(mut self) -> Self {
        self.slot = Some((
            slot_plan::SlotStream::new(self.cap.get(), self.max_polys),
            Vec::new(),
        ));
        self
    }

    /// A slot group of the machine's handles closed, with its LOCAL_BYTES table when it holds a local
    /// sender.
    fn close_slot(&mut self, ids: &[usize]) -> Result<(), Error> {
        let held = &self.slot.as_ref().expect("slot replay").1;
        let mut keys: Vec<Key> = ids.iter().map(|&id| held[id].0).collect();
        if ids.iter().any(|&id| held[id].1) && self.local {
            keys.push(Key::Local(self.locals));
            self.locals += 1;
        }
        self.closed(keys)
    }

    fn polys(&self, shapes: &[(usize, usize)]) -> Result<usize, Error> {
        Ok(stark::multilinear_table::global_layout(shapes, self.cap)
            .map_err(|e| Error::Prover(format!("{e:?}")))?
            .num_polys())
    }

    fn reserve_prepared(&mut self, prepared: &[(usize, usize)]) -> Result<(), Error> {
        if self.slot.is_some() {
            return Ok(());
        }
        if close_for_prepared(&self.open_shapes, prepared, self.cap, self.max_polys)? {
            if self.own.as_ref().is_some_and(|own| !own.keys.is_empty()) {
                self.close_own()?;
            }
            self.open_shapes.clear();
            self.close_main()?;
        }
        Ok(())
    }

    /// [`Packer::place`]'s decisions for a table of `key` and `shape`
    /// (`sends_local`: it has local sends).
    fn place(&mut self, key: Key, shape: (usize, usize), sends_local: bool) -> Result<(), Error> {
        self.place_kind(key, shape, sends_local, None)
    }

    /// [`Self::place`] with the table's kind, which the slot replay needs.
    fn place_kind(
        &mut self,
        key: Key,
        shape: (usize, usize),
        sends_local: bool,
        kind: Option<&str>,
    ) -> Result<(), Error> {
        if sends_local && !self.local {
            return Err(Error::Prover(
                "a local sender outside the format's local lookups".into(),
            ));
        }
        if let Some(own) = self.own.as_mut() {
            if let Key::Streamed(StreamTable::KeccakRnd, _) = key {
                own.shapes.push(shape);
                let shapes = own.shapes.clone();
                let open = !own.keys.is_empty();
                if self.polys(&shapes)? > self.max_polys && open {
                    self.close_own()?;
                }
                let own = self
                    .own
                    .as_mut()
                    .ok_or_else(|| Error::Prover("the plan lost KECCAK_RND's own group".into()))?;
                if own.shapes.is_empty() {
                    own.shapes.push(shape);
                }
                own.local |= sends_local;
                own.keys.push(key);
                return Ok(());
            }
            if matches!(key, Key::Air(_)) && !own.keys.is_empty() {
                self.close_own()?;
            }
        }
        if let Some((stream, held)) = self.slot.as_mut() {
            let kind = kind
                .ok_or_else(|| Error::Prover("the slot replay needs each table's kind".into()))?;
            let id = held.len();
            held.push((key, sends_local));
            for ids in stream.place(id, kind, shape, matches!(key, Key::Streamed(..))) {
                self.close_slot(&ids)?;
            }
            return Ok(());
        }
        self.open_shapes.push(shape);
        if self.polys(&self.open_shapes)? > self.max_polys && !self.open_keys.is_empty() {
            self.open_shapes.clear();
            self.open_shapes.push(shape);
            self.close_main()?;
        }
        self.open_local |= sends_local;
        self.open_keys.push(key);
        Ok(())
    }

    /// The main open group closed ([`Packer::close`]).
    fn close_main(&mut self) -> Result<(), Error> {
        let mut keys = std::mem::take(&mut self.open_keys);
        if std::mem::take(&mut self.open_local) && self.local {
            keys.push(Key::Local(self.locals));
            self.locals += 1;
        }
        self.closed(keys)
    }

    /// KECCAK_RND's own open group closed ([`Packer::close_own`]).
    fn close_own(&mut self) -> Result<(), Error> {
        let Some(own) = self.own.as_mut() else {
            return Ok(());
        };
        let mut keys = std::mem::take(&mut own.keys);
        own.shapes.clear();
        if std::mem::take(&mut own.local) && self.local {
            keys.push(Key::Local(self.locals));
            self.locals += 1;
        }
        self.closed(keys)
    }

    /// [`Packer::send`]'s refusal and record.
    fn closed(&mut self, keys: Vec<Key>) -> Result<(), Error> {
        let reached = self.group_keys.len() + 1;
        if reached > self.max_groups {
            return Err(Error::InvalidTableCounts(format!(
                "a block takes at most {} groups; this one reached {reached} as its groups close",
                self.max_groups
            )));
        }
        self.group_keys.push(keys);
        Ok(())
    }

    /// [`Packer::finish`]'s order: KECCAK_RND's own open group, then the
    /// main one.
    fn finish(mut self) -> Result<Vec<Vec<Key>>, Error> {
        if self.own.as_ref().is_some_and(|own| !own.keys.is_empty()) {
            self.close_own()?;
        }
        if !self.open_keys.is_empty() {
            self.close_main()?;
        }
        if let Some((stream, _)) = self.slot.as_mut() {
            for ids in stream.finish() {
                self.close_slot(&ids)?;
            }
        }
        Ok(self.group_keys)
    }
}

/// Pack counted shapes without creating trace columns or commitments.
pub(crate) fn estimate_groups(
    format: &BlockFormat,
    opts: &ProofOptions,
    tables: &mut Vec<crate::tables::trace_builder::estimate::TableShape>,
    streamed: Vec<(StreamTable, usize)>,
    page_configs: &[crate::tables::page::PageConfig],
) -> Result<usize, Error> {
    use crate::tables::{local_bytes, trace_builder::estimate::TableShape};
    use stark::traits::AIR;

    let shapes: Vec<_> = tables
        .iter()
        .map(|t| (t.main, t.padded_rows.trailing_zeros() as usize))
        .collect();
    let stack = format.chain_config(&shapes).format.stack;
    let mut plan = PackPlan::new(
        stack,
        format.group_polys,
        format.max_groups,
        format.local_lookups(),
        true,
    );
    let indices: std::collections::HashMap<_, _> = tables
        .iter()
        .enumerate()
        .map(|(i, table)| (table.name.clone(), i))
        .collect();
    let mut placed = vec![false; shapes.len()];
    for (table, chunk) in streamed {
        let name = stream_name(table, chunk);
        let i = *indices
            .get(name.as_str())
            .ok_or_else(|| Error::Prover(format!("missing streamed table {name}")))?;
        plan.place(
            Key::Streamed(table, chunk),
            shapes[i],
            format.local_lookups() && table == StreamTable::KeccakRnd,
        )?;
        placed[i] = true;
    }
    let is_keccak_rnd = |i: usize| tables[i].name.starts_with("KECCAK_RND[");
    let pages: Vec<_> = (0..shapes.len())
        .filter(|&i| tables[i].name.starts_with("PAGE"))
        .collect();
    let mut first: Vec<_> = (0..shapes.len()).filter(|&i| is_keccak_rnd(i)).collect();
    let page_tables = block_page_tables(page_configs, format)?;
    let dense = crate::genesis::dense_page_tables(page_configs, &page_tables);
    let (Some(&decode), Some(&bitwise)) = (indices.get("DECODE"), indices.get("BITWISE")) else {
        return Err(Error::Prover(
            "estimate is missing DECODE or BITWISE".into(),
        ));
    };
    let prepared = crate::tables::trace_builder::prepared_handout(
        &mut first, &pages, &dense, decode, true, true,
    );
    let prepared = &first[prepared];
    let prepared_shapes: Vec<_> = prepared.iter().map(|&i| shapes[i]).collect();
    let order =
        crate::tables::trace_builder::hand_on_order_first(shapes.len(), &first, Some(bitwise));
    for i in order.into_iter().filter(|&i| !placed[i]) {
        if i == prepared[0] {
            plan.reserve_prepared(&prepared_shapes)?;
        }
        plan.place(
            Key::Air(i),
            shapes[i],
            format.local_lookups() && is_keccak_rnd(i),
        )?;
    }
    let keys = plan.finish()?;
    let base = tables.len();
    let local_count = keys
        .iter()
        .flatten()
        .filter(|key| matches!(key, Key::Local(_)))
        .count();
    let groups = group_indices(keys, &indices, base)?;
    let air = crate::table_airs::create_local_bytes_air(opts);
    let (main, aux) = air.trace_layout();
    for i in 0..local_count {
        tables.push(TableShape {
            name: format!("LOCAL_BYTES[{i}]"),
            rows: local_bytes::NUM_ROWS,
            padded_rows: local_bytes::NUM_ROWS,
            chunk_rows: local_bytes::NUM_ROWS,
            main,
            aux,
            lookups: air.bus_interactions().len(),
            constraints: air.context().num_transition_constraints,
            group: 0,
        });
    }
    for (group, indices) in groups.iter().enumerate() {
        for &i in indices {
            tables[i as usize].group = group;
        }
    }
    Ok(groups.len())
}

/// Each group's tables as indices into the block's tables: a streamed
/// chunk's AIR by its name in `names`, a rest table's AIR index, the `j`-th
/// LOCAL_BYTES at `base + j` ([`prove_streamed`]'s final layout does the same).
fn group_indices(
    keys: Vec<Vec<Key>>,
    names: &std::collections::HashMap<String, usize>,
    base: usize,
) -> Result<Vec<Vec<u32>>, Error> {
    keys.into_iter()
        .map(|keys| {
            keys.into_iter()
                .map(|key| match key {
                    Key::Local(j) => Ok((base + j) as u32),
                    Key::Air(i) => Ok(i as u32),
                    Key::Streamed(table, index) => names
                        .get(&stream_name(table, index))
                        .map(|&i| i as u32)
                        .ok_or_else(|| {
                            Error::Prover(format!("no AIR for {}", stream_name(table, index)))
                        }),
                })
                .collect::<Result<Vec<u32>, Error>>()
        })
        .collect()
}

/// A test's fault in the early statement, each one ending in a mismatch the
/// final statement catches (and today's path).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EarlyFault {
    #[default]
    None,
    /// The first rest table's rows stated twice what they are.
    DoubledRows,
    /// The replay fed one rest table short.
    ShortReplay,
    /// The early prepared roots' first word changed.
    RootWord,
    /// The early public output's first byte changed.
    PublicOutput,
}

#[cfg(test)]
std::thread_local! {
    /// A test's [`EarlyFault`] for the proves this thread starts.
    static EARLY_FAULT_FOR_TEST: std::cell::Cell<EarlyFault> =
        const { std::cell::Cell::new(EarlyFault::None) };
}

/// Tests only: the early statement's fault for the proves this thread starts
/// ([`EarlyFault::None`]: none).
#[cfg(test)]
pub fn set_early_fault_for_test(fault: EarlyFault) {
    EARLY_FAULT_FOR_TEST.with(|c| c.set(fault));
}

/// The early statement's fault a test set for this thread
/// ([`set_early_fault_for_test`]); outside tests, none.
fn early_fault() -> EarlyFault {
    #[cfg(test)]
    return EARLY_FAULT_FOR_TEST.with(std::cell::Cell::get);
    #[cfg(not(test))]
    EarlyFault::None
}

/// The streamed chunks as the packer placed them, in order: each one's table,
/// index, shape and whether it sends locally ([`early_statement`]'s replay).
type EarlyStreamed = Vec<(StreamTable, usize, (usize, usize), bool)>;

/// What the rest's layout hands the early statement once the run's AIR set is
/// there ([`lay_out_rest_streamed`]): the rows the finish states, the order
/// the rest's tables reach the packer in, each AIR's name, width and local
/// sends, and the statement's fields the header settles.
struct EarlyRest {
    rows: std::sync::mpsc::Receiver<crate::tables::trace_builder::RowsNote>,
    due: Vec<usize>,
    names: Vec<String>,
    widths: Vec<usize>,
    locals: Vec<bool>,
    prepared_run: PreparedRun,
    table_counts: TableCounts,
    runtime_page_ranges: Vec<RuntimePageRange>,
    public_output: Vec<u8>,
    num_private_input_pages: usize,
    fused_memory: [u64; 2],
    word_memory: [u64; 7],
    call_tables: Vec<[u64; 2]>,
    page_configs: Vec<crate::tables::page::PageConfig>,
}

/// The early statement's inputs, beside the layout thread.
struct EarlyIn<'a> {
    streamed: std::sync::mpsc::Receiver<EarlyStreamed>,
    rest: std::sync::mpsc::Receiver<EarlyRest>,
    run_airs: &'a std::sync::OnceLock<VmAirs>,
    format: &'a BlockFormat,
    commit_config: &'a multilinear::whir_chain::ChainConfig,
    deviations: &'a Deviations,
    plan: PackPlan,
    observer: StatementObserver<'a>,
    start: Instant,
    fault: EarlyFault,
}

/// The statement and roots sent to the observer, with their time on the
/// prove's clock.
struct EarlyOutcome {
    sent: Result<(OwnedBlockStatement, Vec<PreparedRoots>, f64), String>,
}

/// ★ The statement predicted before phase A ends: once every streamed chunk
/// is placed, the run's AIR set is there and the finish has told every
/// table's rows (the deduplicating families' as their tables are built), the
/// packer's decisions are replayed over every table's shape in the order the
/// tables reach it ([`PackPlan`]), the prepared stacks are committed under
/// that partition, and `observer` is handed the statement and the roots. A
/// prediction: the caller uses it only if the final statement equals it in
/// every field and the roots are equal. Nothing here fails the prove: any
/// failure says why and sends nothing.
fn early_statement(input: EarlyIn<'_>) -> EarlyOutcome {
    use crate::tables::trace_builder::{RowsNote, UnitRows};
    let EarlyIn {
        streamed,
        rest,
        run_airs,
        format,
        commit_config,
        deviations,
        mut plan,
        observer,
        start,
        fault,
    } = input;
    let sent = (|| -> Result<_, String> {
        if !deviations.prepared_stack.is_empty()
            || deviations.other_prepared
            || !deviations.prepared_points.is_empty()
        {
            return Err("a test's prepared deviations".into());
        }
        let streamed = streamed
            .recv()
            .map_err(|_| "the streamed chunks were never all placed")?;
        let rest = rest
            .recv()
            .map_err(|_| "the rest's layout stopped before its AIR set")?;
        let Ok(RowsNote::Stated(units)) = rest.rows.recv() else {
            return Err("the finish stated no rows".into());
        };
        let n = rest.widths.len();
        if units.len() != n {
            return Err(format!("{} rows stated for {n} tables", units.len()));
        }
        let mut rows: Vec<Option<usize>> = units
            .iter()
            .map(|u| match u {
                UnitRows::Exact(r) => Some(*r),
                UnitRows::Slot | UnitRows::Late => None,
            })
            .collect();
        let mut late = units.iter().filter(|u| **u == UnitRows::Late).count();
        while late > 0 {
            match rest.rows.recv() {
                Ok(RowsNote::Built { position, rows: r }) => {
                    if units.get(position) == Some(&UnitRows::Late)
                        && let Some(slot) = rows.get_mut(position)
                        && slot.replace(r).is_none()
                    {
                        late -= 1;
                    }
                }
                Ok(RowsNote::Stated(_)) => return Err("the rows stated twice".into()),
                Err(_) => return Err(format!("{late} late table(s) never told their rows")),
            }
        }
        if fault == EarlyFault::DoubledRows
            && let Some(p) = rest.due.iter().copied().find(|&p| rows[p].is_some())
            && let Some(r) = rows[p].as_mut()
        {
            *r *= 2;
        }
        // The packer's run: every streamed chunk, then the rest in the order
        // it hands them on (a streamed chunk's slot reaches no packer).
        let names: std::collections::HashMap<String, usize> = rest
            .names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();
        let mut shapes: Vec<Option<(usize, usize)>> = vec![None; n];
        let e = |e: Error| format!("{e:?}");
        for &(table, index, shape, local) in &streamed {
            let at = *names
                .get(&stream_name(table, index))
                .ok_or_else(|| format!("no AIR for {}", stream_name(table, index)))?;
            shapes[at] = Some(shape);
            plan.place_kind(
                Key::Streamed(table, index),
                shape,
                local,
                Some(stream_base(table)),
            )
            .map_err(e)?;
        }
        let due: Vec<usize> = rest
            .due
            .iter()
            .copied()
            .filter(|&p| units[p] != UnitRows::Slot)
            .collect();
        let replayed = match fault {
            EarlyFault::ShortReplay => due.len().saturating_sub(1),
            _ => due.len(),
        };
        for (k, p) in due.into_iter().enumerate() {
            let r = rows[p].ok_or_else(|| format!("table {p}'s rows never told"))?;
            if !r.is_power_of_two() {
                return Err(format!("table {p} states {r} rows"));
            }
            let shape = (rest.widths[p], r.trailing_zeros() as usize);
            if shapes[p].replace(shape).is_some() {
                return Err(format!("table {p} placed twice"));
            }
            if k < replayed {
                if p == rest.prepared_run.first {
                    plan.reserve_prepared(&rest.prepared_run.shapes)
                        .map_err(e)?;
                }
                let kind = slot_plan::kind_of(&rest.names[p]);
                plan.place_kind(Key::Air(p), shape, rest.locals[p], Some(&kind))
                    .map_err(e)?;
            }
        }
        let keys = plan.finish().map_err(e)?;
        let mut shapes: Vec<(usize, usize)> = shapes
            .into_iter()
            .enumerate()
            .map(|(i, s)| s.ok_or_else(|| format!("table {i} has no shape")))
            .collect::<Result<_, _>>()?;
        let locals = keys
            .iter()
            .flatten()
            .filter(|key| matches!(key, Key::Local(_)))
            .count();
        shapes.extend(std::iter::repeat_n(
            (local_bytes::cols::NUM_COLUMNS, local_bytes::LOG_ROWS),
            locals,
        ));
        let groups = group_indices(keys, &names, n).map_err(e)?;
        // Route 2: the same canonical order as the final statement's
        // ([`slot_plan::canonical_order`] over the groups' labels).
        let groups = if ROUTE2_SLOT_GROUPS {
            let tables: Vec<Vec<(String, usize, usize)>> = groups
                .iter()
                .map(|group| {
                    group
                        .iter()
                        .map(|&i| {
                            let i = i as usize;
                            let kind = rest
                                .names
                                .get(i)
                                .map_or("LOCAL_BYTES".to_string(), |name| slot_plan::kind_of(name));
                            (kind, shapes[i].0, shapes[i].1)
                        })
                        .collect()
                })
                .collect();
            let labels = slot_plan::labels_of_groups(&tables, commit_config.format.stack)?;
            slot_plan::stated_groups(&groups, &slot_plan::canonical_order(&labels), n)
        } else {
            groups
        };
        let config = format.chain_config(&shapes);
        if config.log_blowup != commit_config.log_blowup
            || config.log_folding != commit_config.log_folding
            || config.format != commit_config.format
        {
            return Err("the predicted shapes give another config".into());
        }
        let airs = run_airs.get().ok_or("the run's AIR set is not there")?;
        let prepared = prepared_tables(airs, &rest.page_configs, format).map_err(e)?;
        let (prepared, _, _) =
            prover_prepared(prepared, &groups, &config, deviations).map_err(e)?;
        let mut roots = prepared_roots(&prepared);
        drop(prepared);
        if fault == EarlyFault::RootWord
            && let Some(root) = roots.first_mut().and_then(|(_, r)| r.first_mut())
        {
            *root = tampered_root(root);
        }
        let mut public_output = rest.public_output;
        if fault == EarlyFault::PublicOutput {
            match public_output.first_mut() {
                Some(b) => *b ^= 1,
                None => public_output.push(1),
            }
        }
        let statement = OwnedBlockStatement {
            table_num_vars: shapes.iter().map(|&(_, v)| v as u8).collect(),
            runtime_page_ranges: rest.runtime_page_ranges,
            table_counts: rest.table_counts,
            public_output,
            num_private_input_pages: rest.num_private_input_pages,
            groups,
            fused_memory: rest.fused_memory,
            word_memory: rest.word_memory,
            call_tables: rest.call_tables,
            split: None,
        };
        let at = start.elapsed().as_secs_f64();
        observer(statement.view(), &roots);
        Ok((statement, roots, at))
    })();
    EarlyOutcome { sent }
}

/// A root with its first word changed (a test's [`EarlyFault::RootWord`]).
fn tampered_root(
    root: &multilinear::whir_commit::Commitment,
) -> multilinear::whir_commit::Commitment {
    let mut bytes = *root;
    bytes[0] ^= 1;
    bytes
}

/// The first difference between the early and final statements and roots.
pub(crate) fn early_differs(
    early: BlockStatement<'_>,
    early_roots: &[PreparedRoots],
    fin: BlockStatement<'_>,
    roots: &[PreparedRoots],
) -> Option<String> {
    if early.table_num_vars != fin.table_num_vars {
        let at = early
            .table_num_vars
            .iter()
            .zip(fin.table_num_vars)
            .position(|(a, b)| a != b)
            .unwrap_or(early.table_num_vars.len().min(fin.table_num_vars.len()));
        return Some(format!(
            "table {at}: 2^{} predicted, 2^{} built ({} against {} tables)",
            early.table_num_vars.get(at).copied().unwrap_or(0),
            fin.table_num_vars.get(at).copied().unwrap_or(0),
            early.table_num_vars.len(),
            fin.table_num_vars.len()
        ));
    }
    if early.groups != fin.groups {
        let at = early
            .groups
            .iter()
            .zip(fin.groups)
            .position(|(a, b)| a != b)
            .unwrap_or(early.groups.len().min(fin.groups.len()));
        return Some(format!(
            "group {at} differs ({} against {} groups)",
            early.groups.len(),
            fin.groups.len()
        ));
    }
    if format!("{:?}", early.table_counts) != format!("{:?}", fin.table_counts) {
        return Some("the table counts".into());
    }
    if format!("{:?}", early.runtime_page_ranges) != format!("{:?}", fin.runtime_page_ranges) {
        return Some("the runtime page ranges".into());
    }
    if early.public_output != fin.public_output {
        return Some("the public output".into());
    }
    if early.num_private_input_pages != fin.num_private_input_pages {
        return Some("the private input pages".into());
    }
    if early.fused_memory != fin.fused_memory || early.word_memory != fin.word_memory {
        return Some("the memory counts".into());
    }
    if early.call_tables != fin.call_tables {
        return Some("the call tables".into());
    }
    if early_roots != roots {
        return Some("the prepared roots".into());
    }
    None
}

/// Early statements whose final statement differed ([`early_differs`]),
/// since the process started.
static EARLY_MISMATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`EARLY_MISMATCHES`]' count.
pub fn early_statement_mismatches() -> usize {
    EARLY_MISMATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// A streamed chunk laid out: its table, its index, its shape and the table.
type LaidChunk<'a> = (
    StreamTable,
    usize,
    (usize, usize),
    HandoutTable<'a>,
    Option<LocalCounts>,
);

/// One streamed chunk generated and laid out; a regeneration recorder takes
/// the digest of its packed columns, as committed.
fn lay_out_chunk<'a>(
    airs: &'a StreamAirs,
    job: ChunkJob,
    replicated: bool,
    ledger: Option<&memlog::Ledger>,
    recorder: Option<&regen::Recorder>,
) -> Result<LaidChunk<'a>, Error> {
    use std::sync::atomic::Ordering::Relaxed;
    // A memory log: the job leaves the queue as its ops, then its trace.
    let ops = ledger.map_or(0, |ledger| {
        let ops = job.op_bytes();
        ledger.jobs.fetch_sub(ops, Relaxed);
        ledger.laying.fetch_add(ops, Relaxed);
        ops
    });
    if replicated && !job.is_row_records() {
        let (table, index) = (job.table, job.index);
        let counts = job.keccak_local_counts(airs.keccak_rnd_form)?;
        let job = crate::tables::trace_hash::with_seed(airs.trace_seed, || job.defer());
        let air = airs.of_chunk(table, index, job.rows)?;
        let shape = (air.trace_layout().0, job.rows.trailing_zeros() as usize);
        if let Some(ledger) = ledger {
            ledger.laying.fetch_sub(ops, Relaxed);
        }
        let witness =
            cluster::WitnessTable::chunk(Key::Streamed(table, index), air, shape, job, airs.form)
                .hash_streamed_witness(airs);
        return Ok((table, index, shape, witness, counts));
    }
    let mut chunk = job.generate_as(airs.form);
    // A chunk held as its records is never dropped: it has no recipe to
    // digest for.
    if let (Some(recorder), Some(packed)) =
        (recorder.filter(|r| r.digests()), chunk.trace.narrow_main())
    {
        recorder.packed(chunk.table, chunk.index, packed);
    }
    let rows = ledger.map_or(0, |ledger| {
        let rows = memlog::rows_bytes(&chunk.trace);
        ledger.laying.fetch_add(rows, Relaxed);
        ledger.laying.fetch_sub(ops, Relaxed);
        rows
    });
    let height = chunk.trace.main_table.height;
    let shape = (
        chunk.trace.main_table.width,
        height.trailing_zeros() as usize,
    );
    // Held as its records: the card fills its columns as its group uploads
    // it. Written packed (G-pack): laid out narrow from its packed columns,
    // with no transposition.
    let air = airs.of_chunk(chunk.table, chunk.index, height)?;
    if replicated {
        let key = Key::Streamed(chunk.table, chunk.index);
        let counts = cluster::local_counts(airs.keccak_rnd_form, air, &chunk.trace)?;
        if let Some(ledger) = ledger {
            ledger.laying.fetch_sub(rows, Relaxed);
        }
        return Ok((
            chunk.table,
            chunk.index,
            shape,
            cluster::WitnessTable::trace(key, air, shape, chunk.trace, true)
                .hash_streamed_witness(airs),
            counts,
        ));
    }

    let table = if chunk.trace.records_main().is_some() {
        table_of_records(air, &mut chunk.trace, shape)
    } else if chunk.trace.narrow_main().is_some() {
        table_of_narrow(air, &mut chunk.trace, shape)
    } else {
        table_of(air, &mut chunk.trace, shape, true)
    };
    if let Some(ledger) = ledger {
        ledger.laying.fetch_sub(rows, Relaxed);
    }
    // Its local sends counted here, on the layout worker.
    let table = table?;
    let counts = airs.local_counts(&table)?;
    Ok((chunk.table, chunk.index, shape, table.into(), counts))
}

/// The streamed chunks, packed in arrival order: the packer, each chunk's
/// shape, the seconds laying them out (summed over threads) and when the last
/// was placed; and the rest's tables it packed as they were laid out, by AIR
/// index (a streamed rest's).
struct StreamLaid<'a, 'p> {
    packer: Packer<'a, 'p>,
    shapes: Vec<(StreamTable, usize, (usize, usize))>,
    chunks: f64,
    placed_at: f64,
    rest: Vec<(usize, (usize, usize))>,
    /// The most chunks laid out (or in the making) and not yet packed at once;
    /// 0 when nothing bounded them.
    ahead_most: usize,
}

/// A table of the rest laid out, its hand-off position, and any prepared run starting here.
type RestDone<'a> = (usize, Option<PreparedRun>, Result<Placed<'a>, Error>);

/// Each chunk laid out and packed on this thread as it arrives; hands back
/// the run once it is built.
fn stream_inline<'a, 'p>(
    brx: std::sync::mpsc::Receiver<Built>,
    airs: &'a StreamAirs,
    mut packer: Packer<'a, 'p>,
    recorder: Option<&regen::Recorder>,
) -> Result<(StreamLaid<'a, 'p>, Box<Traces>), Error> {
    let mut shapes = Vec::new();
    let mut chunks = 0.0;
    let ledger = packer.ledger;
    for item in brx {
        match item {
            Built::Job(job) => {
                let (seq, kind) = (shapes.len(), job.table);
                let t = Instant::now();
                let (table, index, shape, laid, counts) =
                    lay_out_chunk(airs, *job, packer.replicated, ledger, recorder)?;
                head_log::chunk_laid(seq, stream_base(kind), t);
                chunks += t.elapsed().as_secs_f64();
                shapes.push((table, index, shape));
                packer.place(Key::Streamed(table, index), shape, laid, counts)?;
                head_log::chunk_placed(seq);
            }
            Built::Stream(_) => {
                return Err(Error::Prover(
                    "a streamed rest needs the pipelined layout".into(),
                ));
            }
            Built::Rest(traces) => {
                packer.seal_range_stream()?;
                let placed_at = packer.start.elapsed().as_secs_f64();
                let ahead_most = usize::from(!shapes.is_empty());
                let streamed = StreamLaid {
                    packer,
                    shapes,
                    chunks,
                    placed_at,
                    rest: Vec::new(),
                    ahead_most,
                };
                return Ok((streamed, traces));
            }
        }
    }
    Err(Error::Prover(
        "the builder stopped before the run was built".into(),
    ))
}

/// Streamed chunks laid out (or in the making) and not yet packed, at most so
/// many ([`BlockOptions::layout_ahead`]): a worker takes a permit before it
/// takes a job, so every job taken holds one and the next chunk to pack is
/// never starved; the packer gives it back once the chunk is packed.
struct Permits {
    state: std::sync::Mutex<PermitState>,
    freed: std::sync::Condvar,
}

#[derive(Default)]
struct PermitState {
    free: usize,
    out: usize,
    most: usize,
    closed: bool,
}

impl Permits {
    fn new(n: usize) -> Self {
        Self {
            state: std::sync::Mutex::new(PermitState {
                free: n,
                ..PermitState::default()
            }),
            freed: std::sync::Condvar::new(),
        }
    }

    /// Waits for a permit; `false` once the packer has stopped.
    fn take(&self) -> bool {
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        loop {
            if state.closed {
                return false;
            }
            if state.free > 0 {
                state.free -= 1;
                state.out += 1;
                state.most = state.most.max(state.out);
                return true;
            }
            state = match self.freed.wait(state) {
                Ok(state) => state,
                Err(_) => return false,
            };
        }
    }

    fn give(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.free += 1;
            state.out = state.out.saturating_sub(1);
        }
        self.freed.notify_one();
    }

    /// Wakes every waiting worker for good.
    fn close(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.closed = true;
        }
        self.freed.notify_all();
    }

    fn most(&self) -> usize {
        self.state.lock().map_or(0, |state| state.most)
    }
}

/// Closes the permits when the packer stops, however it stops.
struct ClosePermits<'p>(Option<&'p Permits>);

impl Drop for ClosePermits<'_> {
    fn drop(&mut self) {
        if let Some(permits) = self.0 {
            permits.close();
        }
    }
}

/// The chunks laid out on `workers` threads and packed on one more, in
/// arrival order all the same, so a waiting phase A holds back only the
/// packing; this thread hands them out and, once the run is built, lays out
/// the rest of it (`rest`) while the last chunks are packed. With a streamed
/// rest, `rest` sends the rest's tables to the packer as they are laid out,
/// and it packs them after the chunks, in AIR
/// order, giving each table's bytes back to `gate` as it places it (a
/// streamed rest's byte gate, stopped when the packer stops). Their channel is
/// unbounded: the rest is already in memory, or held under the gate, and a
/// full channel would park the rayon threads phase A's commits need.
#[allow(clippy::too_many_arguments)]
fn stream_pipelined<'a, 'p, R>(
    brx: std::sync::mpsc::Receiver<Built>,
    airs: &'a StreamAirs,
    mut packer: Packer<'a, 'p>,
    workers: usize,
    ahead: Option<usize>,
    gate: Option<&crate::tables::trace_builder::gate::ByteGate>,
    recorder: Option<&regen::Recorder>,
    waits: Option<&ProducerWaits>,
    early: Option<std::sync::mpsc::SyncSender<EarlyStreamed>>,
    rest: impl FnOnce(RestIn, Option<std::sync::mpsc::Sender<RestDone<'a>>>) -> Result<R, Error>,
) -> Result<(StreamLaid<'a, 'p>, R), Error> {
    type Done<'a> = (usize, f64, Result<LaidChunk<'a>, Error>);
    let permits = ahead.map(|k| Permits::new(k + 1));
    let permits = permits.as_ref();
    let ledger = packer.ledger;
    let replicated = packer.replicated;
    std::thread::scope(|scope| {
        let (jtx, jrx) = std::sync::mpsc::sync_channel::<(usize, Box<ChunkJob>)>(workers);
        let jrx = std::sync::Arc::new(std::sync::Mutex::new(jrx));
        let (dtx, drx) = std::sync::mpsc::sync_channel::<Done<'a>>(workers);
        for _ in 0..workers {
            let jrx = std::sync::Arc::clone(&jrx);
            let dtx = dtx.clone();
            scope.spawn(move || {
                loop {
                    let t = Instant::now();
                    if let Some(permits) = permits
                        && !permits.take()
                    {
                        return;
                    }
                    if let Some(waits) = waits {
                        ProducerWaits::add(&waits.worker_permit, t);
                    }
                    // The lock is held for the receive alone. A poisoned lock
                    // means a sibling panicked, which the scope reports.
                    let t = Instant::now();
                    let next = match jrx.lock() {
                        Ok(jobs) => jobs.recv(),
                        Err(_) => Err(std::sync::mpsc::RecvError),
                    };
                    if let Some(waits) = waits {
                        ProducerWaits::add(&waits.worker_recv, t);
                    }
                    let Ok((seq, job)) = next else {
                        if let Some(permits) = permits {
                            permits.give();
                        }
                        return;
                    };
                    let (kind, t) = (job.table, Instant::now());
                    let laid = lay_out_chunk(airs, *job, replicated, ledger, recorder);
                    head_log::chunk_laid(seq, stream_base(kind), t);
                    if dtx.send((seq, t.elapsed().as_secs_f64(), laid)).is_err() {
                        return;
                    }
                }
            });
        }
        // The workers hold the only receivers and senders: once they stop,
        // handing out fails and the packer's loop ends.
        drop(jrx);
        drop(dtx);
        let (rtx, rrx) = std::sync::mpsc::channel::<RestDone<'a>>();
        let placer = scope.spawn(move || -> Result<StreamLaid<'a, 'p>, Error> {
            let _close = ClosePermits(permits);
            let _stop = gate.map(|gate| {
                crate::tables::trace_builder::gate::StopGate(gate, "the packer stopped")
            });
            let mut pending = std::collections::BTreeMap::new();
            let mut next = 0usize;
            let mut shapes = Vec::new();
            let mut early_streamed: EarlyStreamed = Vec::new();
            let mut chunks = 0.0;
            for (seq, secs, laid) in drx {
                chunks += secs;
                pending.insert(seq, laid);
                while let Some(laid) = pending.remove(&next) {
                    let (table, index, shape, laid, counts) = laid?;
                    shapes.push((table, index, shape));
                    if early.is_some() {
                        early_streamed.push((table, index, shape, counts.is_some()));
                    }
                    packer.place(Key::Streamed(table, index), shape, laid, counts)?;
                    head_log::chunk_placed(next);
                    if let Some(permits) = permits {
                        permits.give();
                    }
                    next += 1;
                }
            }
            if !pending.is_empty() {
                return Err(Error::Prover(format!(
                    "streamed chunk {next} was never laid out"
                )));
            }
            packer.seal_range_stream()?;
            let placed_at = packer.start.elapsed().as_secs_f64();
            if let Some(early) = early {
                let _ = early.send(early_streamed);
            }
            // The rest's tables, after every chunk, in AIR order: the first at
            // the block index after the last chunk's.
            if let Some(recorder) = recorder {
                recorder.set_rest_base(shapes.len());
            }
            let mut placed = Vec::new();
            let mut waiting = std::collections::BTreeMap::new();
            let mut next = 0usize;
            for (k, prepared, laid) in rrx {
                waiting.insert(k, (prepared, laid));
                while let Some((prepared, laid)) = waiting.remove(&next) {
                    let (i, shape, table, counts) = laid?;
                    placed.push((i, shape));
                    if let Some(ahead) = &packer.close_ahead
                        && let Some(&(after, told)) = ahead.last.get()
                        && after + 1 == next
                        && told != shape
                    {
                        // Told wrong, the groups may differ from the
                        // packer's own rule's (any partition proves; the
                        // bytes are then not the knob-off ones).
                        eprintln!(
                            "BLOCK PACKER: BITWISE's shape {shape:?} is not the {told:?} it was told"
                        );
                    }
                    if let Some(prepared) = prepared {
                        packer.reserve_prepared(prepared)?;
                    }
                    packer.place(Key::Air(i), shape, table, counts)?;
                    packer.close_ahead_of_bitwise(next)?;
                    if let Some(gate) = gate {
                        gate.release(next);
                    }
                    next += 1;
                }
            }
            if !waiting.is_empty() {
                return Err(Error::Prover(format!(
                    "table {next} of the rest was never laid out"
                )));
            }
            Ok(StreamLaid {
                packer,
                shapes,
                chunks,
                placed_at,
                rest: placed,
                ahead_most: 0,
            })
        });
        let mut handed = 0usize;
        let mut traces = None;
        for item in brx {
            match item {
                Built::Job(job) => {
                    let t = Instant::now();
                    if jtx.send((handed, job)).is_err() {
                        break;
                    }
                    if let Some(waits) = waits {
                        ProducerWaits::add(&waits.layout_send, t);
                    }
                    handed += 1;
                }
                Built::Rest(built) => {
                    traces = Some(RestIn::Whole(built));
                    break;
                }
                Built::Stream(stream) => {
                    traces = Some(RestIn::Stream(stream));
                    break;
                }
            }
        }
        drop(jtx);
        let rest = match traces {
            // A streamed rest is always placed as it is laid out.
            Some(traces @ RestIn::Stream(_)) => Some(rest(traces, Some(rtx))),
            Some(traces) => {
                drop(rtx);
                Some(rest(traces, None))
            }
            None => {
                drop(rtx);
                None
            }
        };
        let mut streamed = placer
            .join()
            .map_err(|_| Error::Prover("the block's packer panicked".into()))??;
        streamed.ahead_most = permits.map_or(0, Permits::most);
        if streamed.shapes.len() != handed {
            return Err(Error::Prover(format!(
                "{} of {handed} streamed chunks packed",
                streamed.shapes.len()
            )));
        }
        let rest = rest.ok_or_else(|| {
            Error::Prover("the builder stopped before the run was built".into())
        })??;
        Ok((streamed, rest))
    })
}

/// The run's tables the windows did not stream, laid out in parallel, and what
/// the statement reads off the run; `marks` are seconds since the prove
/// started. `prepared` is `None` when it is left for after the packing.
struct RestLaid<'a> {
    table_counts: TableCounts,
    /// [`BlockWhirProof::fused_memory`].
    fused_memory: [u64; 2],
    /// [`BlockWhirProof::word_memory`].
    word_memory: [u64; 7],
    /// [`BlockWhirProof::call_tables`].
    call_tables: Vec<[u64; 2]>,
    runtime_page_ranges: Vec<RuntimePageRange>,
    num_private_input_pages: usize,
    public_output: Vec<u8>,
    airs: &'a VmAirs,
    page_configs: Vec<crate::tables::page::PageConfig>,
    refs: Vec<&'a dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>>,
    prepared: Option<Vec<PreparedColumns>>,
    tables: Vec<Placed<'a>>,
    marks: Vec<(&'static str, f64)>,
    /// The five slowest tables to lay out and the first in AIR order, seconds.
    slowest: Vec<(String, f64)>,
    busy: f64,
    /// [`LayoutStamps::packed_rest`].
    packed_rest: (usize, usize),
    /// [`LayoutStamps::records_rest`].
    records_rest: (usize, usize),
    /// Each table's AIR index and when its layout ended (seconds since the
    /// prove started), in AIR order.
    laid_at: Vec<(usize, f64)>,
}

/// `prepared_now`: derive the prepared columns here, before the tables are
/// laid out; otherwise the caller derives them once the groups are sent (phase
/// A reads none of them). `sink`: send each table to the packer as it is laid
/// out, the first in AIR order first, and hand back none.
#[allow(clippy::too_many_arguments)]
fn lay_out_rest<'a>(
    mut traces: Box<Traces>,
    program: &Elf,
    kept: Option<&std::sync::Arc<crate::tables::decode::Decoded>>,
    opts: &ProofOptions,
    format: &BlockFormat,
    run_airs: &'a std::sync::OnceLock<VmAirs>,
    start: Instant,
    prepared_now: bool,
    sink: Option<std::sync::mpsc::Sender<RestDone<'a>>>,
    budget: Option<usize>,
    ledger: Option<&memlog::Ledger>,
    cpu_rows: usize,
    replicated: bool,
    bitwise_slot: Option<&crate::tables::trace_builder::BitwiseSlot>,
    cpu_start: Option<usize>,
    finish_counts: Option<&cluster::range::Job<'_>>,
) -> Result<RestLaid<'a>, Error> {
    let t = Instant::now();
    let at = || start.elapsed().as_secs_f64();
    let mut marks = vec![("rest received", at())];
    let table_counts = traces.table_counts();
    if cpu_start.is_none() {
        validate_block_counts(&table_counts)?;
    }
    // The retired fused tables: none, their pair kept in the statement.
    let fused_memory = [0u64; 2];
    let words = traces.word_counts();
    let word_memory = words.map(|n| n as u64);
    let call_tables = traces.call_counts();
    let calls = crate::call_tables::call_tables_of(&call_tables)?;
    // A worker sending its counts at its finish waits for SHA256_K too when
    // its finish builds one.
    if let Some(early) = finish_counts.and_then(|job| job.counts_at_finish()) {
        early.expect_calls(&call_tables);
    }
    let runtime_page_ranges = traces.runtime_page_ranges();
    let num_private_input_pages = traces
        .page_configs
        .iter()
        .filter(|c| c.is_private_input)
        .count();
    let public_output = traces.public_output_bytes.clone();
    let mut inputs = BlockAirInputs::new(
        opts,
        program,
        rest_cpu_heights(&traces, cpu_rows)?,
        &public_output,
    )?;
    if let Some(decoded) = kept {
        inputs = inputs.with_kept_columns(decoded.clone());
    }
    inputs.cpu_start = cpu_start.unwrap_or(0);
    let mut built = Ok(());
    let airs = run_airs.get_or_init(|| {
        let mut airs = block_airs(
            program,
            opts,
            &table_counts,
            &inputs,
            format.keccak_rnd,
            format.ecdas,
        );
        built = airs.with_word_memory_at(opts, words, &traces.page_configs, format.page_run_log2);
        if built.is_ok() {
            built = airs.with_call_tables(opts, &calls);
        }
        airs
    });
    built?;
    check_page_traces(airs, traces.pages.len())?;
    check_table_count(airs.air_refs().len())?;
    marks.push(("airs", at()));
    let prepared = if prepared_now {
        let prepared = prepared_tables(airs, &traces.page_configs, format)?;
        marks.push(("prepared", at()));
        if let Some(ledger) = ledger {
            ledger.prepared.store(
                prepared_bytes(&prepared),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        Some(prepared)
    } else {
        None
    };
    let page_configs = traces.page_configs.clone();
    let refs = airs.air_refs();
    let pairs = airs.air_trace_pairs(&mut traces);
    let built: Vec<_> = pairs
        .into_iter()
        .zip(refs.iter().copied())
        .enumerate()
        .filter(|(_, ((_, trace, _), _))| trace.main_table.width != 0)
        .collect();
    // Each table's seconds and when its layout ended, for the readout.
    let timed = std::sync::Mutex::new(Vec::with_capacity(built.len()));
    let laid_at = std::sync::Mutex::new(Vec::with_capacity(built.len()));
    let narrow_tables = std::sync::atomic::AtomicUsize::new(0);
    let narrow_bytes = std::sync::atomic::AtomicUsize::new(0);
    let records_tables = std::sync::atomic::AtomicUsize::new(0);
    let records_bytes = std::sync::atomic::AtomicUsize::new(0);
    let lay_out = |(i, ((_, trace, _), air)): (usize, ((_, &mut TraceTable<F, E>, _), _))| {
        let t = Instant::now();
        let shape = (
            trace.main_table.width,
            trace.main_table.height.trailing_zeros() as usize,
        );
        let rows = ledger.map_or(0, |_| memlog::rows_bytes(trace));
        let laid = if replicated {
            if let Some(slot) = bitwise_slot.filter(|_| i == 0) {
                cluster::WitnessTable::bitwise(air, shape, slot)
                    .map(|table| (i, shape, table, None))
            } else {
                cluster::local_counts(format.keccak_rnd, air, trace).map(|counts| {
                    let trace =
                        std::mem::replace(trace, TraceTable::from_columns_main(Vec::new(), 1));
                    let table = cluster::WitnessTable::trace(Key::Air(i), air, shape, trace, true);
                    (i, shape, table, counts)
                })
            }
            .and_then(|laid| cluster::note_finish_counts(finish_counts, &laid.2).map(|()| laid))
        } else {
            if let Some(records) = trace.records_main() {
                use std::sync::atomic::Ordering::Relaxed;
                records_tables.fetch_add(1, Relaxed);
                records_bytes.fetch_add(records.bytes(), Relaxed);
                table_of_records(air, trace, shape)
            } else if let Some(packed) = trace.narrow_main() {
                use std::sync::atomic::Ordering::Relaxed;
                narrow_tables.fetch_add(1, Relaxed);
                narrow_bytes.fetch_add(packed.data().len(), Relaxed);
                table_of_narrow(air, trace, shape)
            } else {
                table_of(air, trace, shape, true)
            }
            .and_then(|table| {
                let counts = local_counts_under(format.keccak_rnd, &table)?;
                Ok((i, shape, table.into(), counts))
            })
        };
        if let Ok(mut laid_at) = laid_at.lock() {
            laid_at.push((i, start.elapsed().as_secs_f64()));
        }
        if let (Some(ledger), Ok((_, _, table, _))) = (ledger, &laid) {
            use std::sync::atomic::Ordering::Relaxed;
            ledger.rest.fetch_sub(rows, Relaxed);
            ledger.rest_laid.fetch_add(table.bytes(), Relaxed);
        }
        if let Ok(mut timed) = timed.lock() {
            timed.push((i, t.elapsed().as_secs_f64()));
        }
        laid
    };
    let rows_of = |(_, ((_, trace, _), _)): &(usize, ((_, &mut TraceTable<F, E>, _), _))| {
        memlog::rows_bytes(trace)
    };
    let tables: Vec<Placed<'a>> = match (sink, budget) {
        (None, None) => built
            .into_par_iter()
            .map(&lay_out)
            .collect::<Result<_, Error>>()?,
        (None, Some(budget)) => {
            let mut tables = Vec::with_capacity(built.len());
            for wave in waves(built, budget, rows_of) {
                tables.extend(
                    wave.into_par_iter()
                        .map(&lay_out)
                        .collect::<Result<Vec<_>, Error>>()?,
                );
            }
            tables
        }
        (Some(sink), Some(budget)) => {
            // Each wave's tables to the packer in AIR order once it is laid
            // out.
            let mut k = 0usize;
            for wave in waves(built, budget, rows_of) {
                let laid: Vec<_> = wave.into_par_iter().map(&lay_out).collect();
                for laid in laid {
                    // A packer that stopped has its own error to report.
                    let _ = sink.send((k, None, laid));
                    k += 1;
                }
            }
            Vec::new()
        }
        (Some(sink), None) => {
            // FIFO: the tables that close the next group are laid out first.
            rayon::scope_fifo(|scope| {
                for (k, table) in built.into_iter().enumerate() {
                    let sink = sink.clone();
                    let lay_out = &lay_out;
                    scope.spawn_fifo(move |_| {
                        let laid = lay_out(table);
                        // A packer that stopped has its own error to report.
                        let _ = sink.send((k, None, laid));
                    });
                }
            });
            Vec::new()
        }
    };
    marks.push(("rest laid out", at()));
    if let Some(ledger) = ledger {
        // What is left of the run's tables (those no AIR proves: a padded
        // table of an unused chip) goes with `traces` as this returns.
        ledger.rest.store(0, std::sync::atomic::Ordering::Relaxed);
        ledger.line("rest laid out");
    }
    let mut timed = timed.into_inner().unwrap_or_default();
    let first = timed.iter().map(|&(i, _)| i).min();
    timed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut slowest: Vec<(String, f64)> = timed
        .iter()
        .take(5)
        .map(|&(i, secs)| (refs[i].name().to_string(), secs))
        .collect();
    if let Some(&(i, secs)) = first.and_then(|f| timed.iter().find(|&&(i, _)| i == f)) {
        slowest.push((format!("first in AIR order: {}", refs[i].name()), secs));
    }
    Ok(RestLaid {
        table_counts,
        fused_memory,
        word_memory,
        call_tables,
        runtime_page_ranges,
        num_private_input_pages,
        public_output,
        airs,
        page_configs,
        refs,
        prepared,
        tables,
        marks,
        slowest,
        busy: t.elapsed().as_secs_f64(),
        packed_rest: (narrow_tables.into_inner(), narrow_bytes.into_inner()),
        records_rest: (records_tables.into_inner(), records_bytes.into_inner()),
        laid_at: {
            let mut laid_at = laid_at.into_inner().unwrap_or_default();
            laid_at.sort_unstable_by_key(|&(i, _)| i);
            laid_at
        },
    })
}

/// The KECCAK_RND tables' own AIRs, for the streamed rest that lays them out
/// while the run's set is built beside them ([`rest_airs_beside`]): built on
/// first use as [`crate::block_airs`] builds that family, and checked against
/// the run's set once it exists.
#[derive(Clone, Copy)]
struct EarlyAirs<'a> {
    airs: &'a std::sync::OnceLock<Vec<crate::VmAir>>,
    /// A test's fault: each AIR named for the next table.
    misnamed: bool,
}

/// An AIR borrowed for `'a` (the run's set's, or a table's own).
type AirRef<'a> = &'a dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>;

/// KECCAK_RND's places in AIR order: its range among the chunked tables.
fn keccak_rnd_range(counts: &TableCounts) -> Result<std::ops::Range<usize>, Error> {
    chunked_table_ranges(counts)
        .into_iter()
        .find(|(name, ..)| *name == "KECCAK_RND")
        .map(|(_, range, _)| range)
        .ok_or_else(|| Error::Prover("no KECCAK_RND range among the chunked tables".into()))
}

/// Refuses an AIR a table was laid out with that is not the run's AIR at its
/// place: its name, shape, constraint count and interactions.
fn same_air(laid: AirRef<'_>, run: AirRef<'_>) -> Result<(), Error> {
    if laid.name() != run.name()
        || laid.trace_layout() != run.trace_layout()
        || laid.num_transition_constraints() != run.num_transition_constraints()
        || laid.bus_interactions() != run.bus_interactions()
    {
        return Err(Error::Prover(format!(
            "a table laid out with {}, the run's AIR at its place is {}",
            laid.name(),
            run.name()
        )));
    }
    Ok(())
}

/// The rest as the finish streams it ([`RestStream`]): each table laid out
/// narrow as it comes (wide ones through [`table_of`]) and sent to the packer
/// in AIR order (`sink`), every table checked against the run's AIRs built
/// from the header ([`RestOrder`]). The prepared columns are left for after
/// the packing, as on the pipelined path.
///
/// With `early` and KECCAK_RND handed on first, the run's AIR set is built on
/// a thread of its own while the KECCAK_RND tables are laid out with their
/// own AIRs ([`EarlyAirs`]) and sent on; the first table after them waits for
/// the set, which then admits the early tables in their order and checks
/// their AIRs against its own ([`same_air`]).
#[allow(clippy::too_many_arguments)]
fn lay_out_rest_streamed<'a>(
    stream: Box<RestStream>,
    program: &Elf,
    kept: Option<&std::sync::Arc<crate::tables::decode::Decoded>>,
    opts: &ProofOptions,
    run_airs: &'a std::sync::OnceLock<VmAirs>,
    early: Option<EarlyAirs<'a>>,
    start: Instant,
    sink: Option<std::sync::mpsc::Sender<RestDone<'a>>>,
    ledger: Option<&memlog::Ledger>,
    recorder: Option<&regen::Recorder>,
    keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm,
    ecdas: crate::tables::ecdas::EcdasForm,
    page_run_log2: u8,
    close_ahead: Option<std::sync::Arc<CloseAhead>>,
    early_rest: Option<std::sync::mpsc::SyncSender<EarlyRest>>,
    replicated: bool,
    bitwise_slot: Option<&crate::tables::trace_builder::BitwiseSlot>,
    cpu_start: Option<usize>,
    finish_counts: Option<&cluster::range::Job<'_>>,
) -> Result<RestLaid<'a>, Error> {
    use std::sync::atomic::Ordering::Relaxed;
    let sink =
        sink.ok_or_else(|| Error::Prover("a streamed rest needs the packer's sink".into()))?;
    let at = || start.elapsed().as_secs_f64();
    let mut marks = vec![("rest received", at())];
    let RestStream {
        header,
        tables,
        rows,
    } = *stream;
    if cpu_start.is_none() {
        validate_block_counts(&header.table_counts)?;
    }
    // The finish cut its page tables at the format's page runs.
    if header.page_run_log2 != page_run_log2 {
        return Err(Error::Prover(format!(
            "the finish cut its pages at runs of 2^{}, the format's are 2^{page_run_log2}",
            header.page_run_log2
        )));
    }
    // The retired fused tables: none, their pair kept in the statement.
    let fused_memory = [0u64; 2];
    let words = header.word_counts;
    let word_memory = words.map(|n| n as u64);
    // The call tables the finish's plan counted, read as the verifier reads a
    // statement's: the run's AIRs hold their tables, and a table streamed
    // that is not one of them is refused at its place.
    let call_tables = header.call_counts.clone();
    let calls = crate::call_tables::call_tables_of(&call_tables)?;
    // A worker sending its counts at its finish waits for SHA256_K too when
    // its finish builds one.
    if let Some(early) = finish_counts.and_then(|job| job.counts_at_finish()) {
        early.expect_calls(&call_tables);
    }
    let runtime_page_ranges = header.runtime_page_ranges();
    let num_private_input_pages = header
        .page_configs
        .iter()
        .filter(|c| c.is_private_input)
        .count();
    // The constraint set's parts in seconds (its inputs, its tables' AIRs,
    // the memory format's AIRs), for the BLOCK REST AIRS SPLIT line.
    let air_split: std::sync::Mutex<Option<[f64; 3]>> = std::sync::Mutex::new(None);
    let build_airs = || -> Result<&'a VmAirs, Error> {
        let t = Instant::now();
        let mut inputs = BlockAirInputs::new(
            opts,
            program,
            header.cpu_heights.clone(),
            &header.public_output_bytes,
        )?;
        if let Some(decoded) = kept {
            inputs = inputs.with_kept_columns(decoded.clone());
        }
        inputs.cpu_start = cpu_start.unwrap_or(0);
        let inputs_secs = t.elapsed().as_secs_f64();
        let mut parts = None;
        let mut built = Ok(());
        let airs = run_airs.get_or_init(|| {
            let t = Instant::now();
            let mut airs = block_airs(
                program,
                opts,
                &header.table_counts,
                &inputs,
                keccak_rnd,
                ecdas,
            );
            let tables_secs = t.elapsed().as_secs_f64();
            let t = Instant::now();
            built = airs.with_word_memory_at(opts, words, &header.page_configs, page_run_log2);
            if built.is_ok() {
                built = airs.with_call_tables(opts, &calls);
            }
            parts = Some((tables_secs, t.elapsed().as_secs_f64()));
            airs
        });
        if let (Some((tables_secs, memory_secs)), Ok(mut split)) = (parts, air_split.lock()) {
            *split = Some([inputs_secs, tables_secs, memory_secs]);
        }
        built?;
        check_table_count(airs.air_refs().len())?;
        Ok(airs)
    };
    let mut timed: Vec<(usize, f64)> = Vec::new();
    let mut laid_at: Vec<(usize, f64)> = Vec::new();
    let (mut narrow_tables, mut narrow_bytes) = (0usize, 0usize);
    let (mut records_tables, mut records_bytes) = (0usize, 0usize);
    let mut k = 0usize;
    // One table laid out with `air` and sent to the packer.
    let mut lay_one = |air: AirRef<'a>,
                       position: usize,
                       mut trace: TraceTable<F, E>,
                       marks: &mut Vec<(&'static str, f64)>,
                       prepared: Option<PreparedRun>| {
        if k == 0 {
            marks.push(("rest first received", at()));
        }
        let t = Instant::now();
        let shape = (
            trace.main_table.width,
            trace.main_table.height.trailing_zeros() as usize,
        );
        let rows = memlog::rows_bytes(&trace);
        let laid = if replicated {
            if let Some(slot) = bitwise_slot.filter(|_| position == 0) {
                cluster::WitnessTable::bitwise(air, shape, slot)
                    .map(|table| (position, shape, table, None))
            } else {
                cluster::local_counts(keccak_rnd, air, &trace).map(|counts| {
                    let table =
                        cluster::WitnessTable::trace(Key::Air(position), air, shape, trace, true);
                    (position, shape, table, counts)
                })
            }
            .and_then(|laid| cluster::note_finish_counts(finish_counts, &laid.2).map(|()| laid))
        } else {
            let table = if let Some(records) = trace.records_main() {
                // Never dropped, so never one phase B builds again.
                records_tables += 1;
                records_bytes += records.bytes();
                table_of_records(air, &mut trace, shape)
            } else if let Some(packed) = trace.narrow_main() {
                narrow_tables += 1;
                narrow_bytes += packed.data().len();
                // A table phase B can build again from the kept lists (N3): its
                // place among the rest's, before the packer places it.
                if let (Some(recorder), Some((family, j))) = (
                    recorder,
                    crate::tables::trace_builder::RegenFamily::of_air(air.name()),
                ) {
                    recorder.rest_tag(k, family, j);
                }
                table_of_narrow(air, &mut trace, shape)
            } else {
                table_of(air, &mut trace, shape, true)
            };

            table.and_then(|table| {
                let counts = local_counts_under(keccak_rnd, &table)?;
                Ok((position, shape, table.into(), counts))
            })
        };
        let secs = t.elapsed().as_secs_f64();
        timed.push((position, secs));
        laid_at.push((position, at()));
        if let (Some(ledger), Ok((_, _, table, _))) = (ledger, &laid) {
            ledger.rest.fetch_sub(rows, Relaxed);
            ledger.rest_laid.fetch_add(table.bytes(), Relaxed);
        }
        // A packer that stopped has its own error to report.
        let _ = sink.send((k, prepared, laid));
        k += 1;
    };
    let mut tables = tables.into_iter();
    // The tables laid out before the AIR set was there, by position and
    // width (`None`: not built here), with the AIR each was laid out with;
    // the first table after them, held for the set.
    let mut before: Vec<(usize, Option<usize>, Option<AirRef<'a>>)> = Vec::new();
    let mut held = None;
    let airs = match early.filter(|_| header.keccak_rnd_first) {
        Some(early) => {
            let range = keccak_rnd_range(&header.table_counts)?;
            let own = early.airs.get_or_init(|| {
                (0..range.len())
                    .map(|i| {
                        let i = if early.misnamed { i + 1 } else { i };
                        Box::new(
                            crate::table_airs::create_keccak_rnd_air_for(opts, keccak_rnd)
                                .with_name(&format!("KECCAK_RND[{i}]")),
                        ) as crate::VmAir
                    })
                    .collect()
            });
            marks.push(("rest airs beside", at()));
            let (airs, ready) = std::thread::scope(|scope| -> Result<_, Error> {
                let build = std::thread::Builder::new()
                    .name("rest-airs".into())
                    .spawn_scoped(scope, build_airs)
                    .map_err(|e| Error::Prover(format!("the AIR set's thread: {e}")))?;
                // The early tables laid out while the set was still building.
                let mut ready = 0usize;
                while before.len() < range.len() {
                    let Some(emitted) = tables.next() else {
                        break;
                    };
                    let crate::tables::trace_builder::Emitted { position, table } = emitted;
                    if !range.contains(&position) {
                        held = Some(crate::tables::trace_builder::Emitted { position, table });
                        break;
                    }
                    let Some(trace) = table else {
                        before.push((position, None, None));
                        continue;
                    };
                    let air: AirRef<'a> = own[position - range.start].as_ref();
                    before.push((position, Some(trace.main_table.width), Some(air)));
                    if !build.is_finished() {
                        ready += 1;
                    }
                    lay_one(air, position, trace, &mut marks, None);
                }
                let airs = build
                    .join()
                    .map_err(|_| Error::Prover("the AIR set's thread panicked".into()))??;
                Ok((airs, ready))
            })?;
            eprintln!(
                "BLOCK REST AIRS: beside · {} KECCAK_RND table(s) laid out before the rest's \
                 next table, {ready} of them while the AIR set was building",
                before.len()
            );
            airs
        }
        None => build_airs()?,
    };
    marks.push(("airs", at()));
    if let Some([inputs, tables, memory]) = air_split.lock().ok().and_then(|split| *split) {
        eprintln!(
            "BLOCK REST AIRS SPLIT: the constraint set by part · inputs {inputs:.3}s · tables' AIRs {tables:.3}s · \
             the memory format's AIRs {memory:.3}s"
        );
    }
    let refs = airs.air_refs();
    let mut first = if header.keccak_rnd_first {
        let names: Vec<&str> = refs.iter().map(|air| air.name()).collect();
        keccak_rnd_positions(&header.table_counts, &names)?
    } else {
        Vec::new()
    };
    let keccak_rnd_due = first.len();
    let pages = page_positions(airs)?;
    let decode = decode_table_index(&refs)?;
    let prepared = crate::tables::trace_builder::prepared_handout(
        &mut first,
        &pages,
        &header.dense_page_tables,
        decode,
        header.pages_first,
        header.bitwise_last,
    );
    let prepared = &first[prepared];
    let mut prepared_run = Some(PreparedRun {
        first: prepared[0],
        shapes: prepared
            .iter()
            .map(|&i| {
                let log_rows = if i == decode {
                    header.decode_rows.trailing_zeros() as usize
                } else {
                    crate::tables::page_w::NUM_VARS
                };
                (refs[i].trace_layout().0, log_rows)
            })
            .collect(),
    });
    let mut order = RestOrder::with_first(
        refs.iter().map(|air| air.trace_layout().0).collect(),
        &first,
        header.bitwise_last,
    );
    if header.bitwise_last && refs.first().map(|air| air.name()) != Some("BITWISE") {
        return Err(Error::Prover(
            "the rest's BITWISE goes last, but BITWISE is not the rest's first table".into(),
        ));
    }
    if header.keccak_rnd_first {
        eprintln!(
            "BLOCK REST ORDER: KECCAK_RND first · {} table(s) at [{}]",
            keccak_rnd_due,
            first[..keccak_rnd_due]
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
    }
    if header.pages_first {
        eprintln!(
            "BLOCK REST ORDER: the page tables next · {} table(s) at {}..{}",
            pages.len(),
            pages.first().copied().unwrap_or(0),
            pages.last().map_or(0, |p| p + 1)
        );
    }
    // The early statement ([`early_statement`]): the rows the finish states,
    // the order the packer is handed the rest in, and what the header
    // settles, now that the AIR set is there.
    if let (Some(early_rest), Some(rows)) = (early_rest, rows) {
        let _ = early_rest.send(EarlyRest {
            rows,
            due: order.due.clone(),
            names: refs.iter().map(|air| air.name().to_string()).collect(),
            widths: refs.iter().map(|air| air.trace_layout().0).collect(),
            locals: refs
                .iter()
                .map(|air| {
                    keccak_rnd.byte_lookups_local()
                        && local_bytes::sends_local(air.bus_interactions())
                })
                .collect(),
            prepared_run: prepared_run.clone().expect("the prepared run is still due"),
            table_counts: header.table_counts.clone(),
            runtime_page_ranges: runtime_page_ranges.clone(),
            public_output: header.public_output_bytes.clone(),
            num_private_input_pages,
            fused_memory,
            word_memory,
            call_tables: call_tables.clone(),
            page_configs: header.page_configs.clone(),
        });
        marks.push(("early sent", at()));
    }
    // The tables laid out before the set: admitted in their order, each AIR
    // the run's own.
    for &(position, width, air) in &before {
        order.admit(position, width)?;
        if let Some(air) = air {
            let run = refs
                .get(position)
                .ok_or_else(|| Error::Prover(format!("table {position} is past the AIR set")))?;
            same_air(air, *run)?;
        }
    }
    // The rest's messages sent so far (each table laid out is one).
    let mut sent = before
        .iter()
        .filter(|(_, width, _)| width.is_some())
        .count();
    // BITWISE's shape, a fixed table's: its AIR's columns, 2^20 rows.
    let bitwise_shape = (
        refs.first().map_or(0, |air| air.trace_layout().0),
        crate::tables::bitwise::NUM_ROWS.trailing_zeros() as usize,
    );
    for crate::tables::trace_builder::Emitted { position, table } in held.into_iter().chain(tables)
    {
        order.admit(position, table.as_ref().map(|t| t.main_table.width))?;
        let Some(trace) = table else {
            continue;
        };
        // BITWISE handed last and the only table left once this one is laid
        // out: the packer is told before this table reaches it.
        if let Some(ahead) = &close_ahead
            && header.bitwise_last
            && position != 0
            && order.only_due(0)
        {
            let _ = ahead.last.set((sent, bitwise_shape));
        }
        let prepared = prepared_run.take_if(|run| run.first == position);
        lay_one(refs[position], position, trace, &mut marks, prepared);
        sent += 1;
    }
    order.finish()?;
    marks.push(("rest laid out", at()));
    if let Some(ledger) = ledger {
        ledger.line("rest laid out");
    }
    let busy = timed.iter().map(|&(_, secs)| secs).sum();
    let first = timed.first().map(|&(i, _)| i);
    let mut slowest_of = timed.clone();
    slowest_of.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut slowest: Vec<(String, f64)> = slowest_of
        .iter()
        .take(5)
        .map(|&(i, secs)| (refs[i].name().to_string(), secs))
        .collect();
    if let Some(&(i, secs)) = first.and_then(|f| timed.iter().find(|&&(i, _)| i == f)) {
        slowest.push((format!("first in AIR order: {}", refs[i].name()), secs));
    }
    let crate::tables::trace_builder::RestHeader {
        table_counts,
        page_configs,
        public_output_bytes,
        ..
    } = header;
    Ok(RestLaid {
        table_counts,
        fused_memory,
        word_memory,
        call_tables,
        runtime_page_ranges,
        num_private_input_pages,
        public_output: public_output_bytes,
        airs,
        page_configs,
        refs,
        prepared: None,
        tables: Vec::new(),
        marks,
        slowest,
        busy,
        packed_rest: (narrow_tables, narrow_bytes),
        records_rest: (records_tables, records_bytes),
        laid_at,
    })
}

/// `items` in order, cut into consecutive waves of at most `budget` bytes
/// (`bytes` of an item); a wave holds at least one item.
pub(crate) fn waves<T>(items: Vec<T>, budget: usize, bytes: impl Fn(&T) -> usize) -> Vec<Vec<T>> {
    let mut waves: Vec<Vec<T>> = Vec::new();
    let mut held = 0usize;
    for item in items {
        let b = bytes(&item);
        match waves.last_mut() {
            Some(wave) if !wave.is_empty() && held + b <= budget => {
                held += b;
                wave.push(item);
            }
            _ => {
                held = b;
                waves.push(vec![item]);
            }
        }
    }
    waves
}

/// What the layout thread knows once the run is built: the statement, the AIR
/// order's shapes, and each group's tables as AIR indices.
struct Laid {
    table_names: Vec<String>,
    table_counts: TableCounts,
    /// [`BlockWhirProof::fused_memory`].
    fused_memory: [u64; 2],
    /// [`BlockWhirProof::word_memory`].
    word_memory: [u64; 7],
    /// [`BlockWhirProof::call_tables`].
    call_tables: Vec<[u64; 2]>,
    runtime_page_ranges: Vec<RuntimePageRange>,
    num_private_input_pages: usize,
    public_output: Vec<u8>,
    shapes: Vec<(usize, usize)>,
    groups: Vec<Vec<u32>>,
    /// The prepared tables' columns ([`prepared_tables`]).
    prepared: Vec<PreparedColumns>,
    busy: f64,
    layout: LayoutStamps,
    /// Each streamed chunk's table and index, and its AIR index.
    streamed_air: Vec<(StreamTable, usize, usize)>,
    /// Route 2 pair: the assembled statement's split record (`None` elsewhere).
    split: Option<slot_plan::Split>,
}

impl Laid {
    fn statement<'a>(&'a self, table_num_vars: &'a [u8]) -> BlockStatement<'a> {
        self.statement_of(table_num_vars, &self.groups)
    }

    /// The statement with `groups` stated (route 2's canonical order).
    fn statement_of<'a>(
        &'a self,
        table_num_vars: &'a [u8],
        groups: &'a [Vec<u32>],
    ) -> BlockStatement<'a> {
        BlockStatement {
            table_num_vars,
            runtime_page_ranges: &self.runtime_page_ranges,
            table_counts: &self.table_counts,
            public_output: &self.public_output,
            num_private_input_pages: self.num_private_input_pages,
            groups,
            fused_memory: self.fused_memory,
            word_memory: self.word_memory,
            call_tables: &self.call_tables,
            split: self.split,
        }
    }
}

/// Local witness path of the range-levels reference. Its only whole-block
/// verification is the file check in the reference entry point.
#[cfg(test)]
pub(crate) fn prove_range_reference(
    elf: &[u8],
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    cuts: &[usize],
    clock: cluster::stages::Clock,
) -> Result<
    (
        BlockWhirProof,
        Vec<PreparedRoots>,
        crate::lfm::cluster_levels::LeafOwners,
    ),
    Error,
> {
    prove_range_reference_program(elf.into(), input, opts, format, options, cuts, clock)
        .map(|(proof, roots, owners, _)| (proof, roots, owners))
}

/// ★ Design B change U on two cards, the corpus census: the range statement, the leaf owners and
/// the cycles of a range attempt over `cuts`, nothing committed or proved
/// ([`cluster::range::statement_local`]).
pub(crate) fn range_statement_program(
    program: BlockProgram<'_>,
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    cuts: &[usize],
) -> Result<
    (
        OwnedBlockStatement,
        crate::lfm::cluster_levels::LeafOwners,
        u64,
    ),
    Error,
> {
    let window =
        cluster::tcp::validate_options(options).map_err(|e| Error::Prover(e.to_string()))?;
    check_memory_format(format)?;
    let parsed = program.parse()?;
    lock_block_pool();
    cluster::range::statement_local(
        cuts,
        parsed.as_ref(),
        program.elf,
        input,
        window,
        opts,
        format,
        options,
    )
}

pub(crate) fn prove_range_reference_program(
    program: BlockProgram<'_>,
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    cuts: &[usize],
    clock: cluster::stages::Clock,
) -> Result<
    (
        BlockWhirProof,
        Vec<PreparedRoots>,
        crate::lfm::cluster_levels::LeafOwners,
        u64,
    ),
    Error,
> {
    let window =
        cluster::tcp::validate_options(options).map_err(|e| Error::Prover(e.to_string()))?;
    check_memory_format(format)?;
    let parsed = program.parse()?;
    lock_block_pool();
    clock.mark("input-checked");
    let roots = std::sync::OnceLock::new();
    let mut owners = Default::default();
    let mut stamps = BlockStamps::default();
    let proof = {
        cluster::range::prove_local(
            cuts,
            None,
            parsed.as_ref(),
            program.elf,
            input,
            window,
            opts,
            format,
            options,
            &|_, prepared| {
                let _ = roots.set(prepared.to_vec());
            },
            &|_| {},
            &mut stamps,
            Some(&mut owners),
            clock,
        )
    }?;
    let roots = roots
        .into_inner()
        .ok_or_else(|| Error::Prover("missing reference prepared roots".into()))?;
    Ok((proof, roots, owners, stamps.executor.cycles))
}

/// The block's proof with the build streamed into phase A: a builder thread
/// collects the run in windows of `window` cycles ([`WindowedTraceBuilder`])
/// and hands each full chunk over as it completes; a layout thread lays each
/// one out and packs the tables, in arrival order, into groups of at most
/// `format.group_polys` stacked polynomials; this thread commits each group as
/// it closes. When the run is built the rest of its tables join the packing.
/// The groups are the statement's ([`BlockWhirProof::groups`]).
#[allow(clippy::too_many_arguments)]
fn prove_streamed(
    program: &Elf,
    elf_bytes: &[u8],
    private_inputs: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    packing: SlotPacking,
    inproc: Option<multilinear_block::InprocWorkers>,
    on_statement: StatementObserver<'_>,
    early_statement_to: Option<StatementObserver<'_>>,
    on_group: GroupObserver<'_>,
    stamps: &mut BlockStamps,
) -> Result<BlockWhirProof, Error> {
    #[cfg(test)]
    if !deviations.host_only
        && let Some(cuts) = cluster::range::configured()?
    {
        if inproc.is_some_and(|workers| workers.count() != cuts.len() + 1) {
            return Err(Error::Prover(
                "in-process worker count must match the range list".into(),
            ));
        }
        return cluster::range::prove_local(
            &cuts,
            inproc,
            program,
            elf_bytes,
            private_inputs,
            window,
            opts,
            format,
            options,
            on_statement,
            on_group,
            stamps,
            None,
            cluster::stages::Clock::default(),
        );
    }
    let airs = cluster::HostAirs::new(opts, format, options);
    let replica_airs;
    let pass = match inproc {
        Some(workers) if !deviations.host_only => {
            replica_airs = (0..workers.count())
                .map(|_| cluster::HostAirs::new(opts, format, options))
                .collect::<Vec<_>>();
            cluster::Pass::Coordinator {
                workers,
                airs: &replica_airs,
            }
        }
        _ => cluster::Pass::Local,
    };
    match cluster::tcp::with_settings(None, || {
        prove_streamed_on_host(
            program,
            elf_bytes,
            private_inputs,
            window,
            opts,
            format,
            options,
            deviations,
            packing,
            pass,
            &airs,
            on_statement,
            early_statement_to,
            on_group,
            stamps,
        )
    })? {
        cluster::Run::Proof(proof) => Ok(proof),
        _ => unreachable!("the coordinator has the proof"),
    }
}

#[allow(clippy::large_enum_variant)]
enum StreamPhaseA<'a> {
    Local(Result<cluster::Committed<'a>, multilinear::Error>),
    Drained(Drained),
    Plan(Result<cluster::Plan, Error>),
    Owned(Result<cluster::Owned<'a>, Error>),
    Range(Result<(Vec<CommitAssignment<'a>>, cluster::Owned<'a>), Error>),
}

#[allow(clippy::too_many_arguments)]
fn prove_streamed_on_host<'a>(
    program: &Elf,
    elf_bytes: &[u8],
    private_inputs: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    packing: SlotPacking,
    pass: cluster::Pass<'a, '_>,
    airs: &'a cluster::HostAirs,
    on_statement: StatementObserver<'_>,
    early_statement_to: Option<StatementObserver<'_>>,
    on_group: GroupObserver<'_>,
    stamps: &mut BlockStamps,
) -> Result<cluster::Run<'a>, Error> {
    let replicated = !matches!(pass, cluster::Pass::Local);
    let range = match pass {
        cluster::Pass::Range(range) => Some(range),
        _ => None,
    };
    let terminal = range.is_none_or(cluster::range::Job::terminal);
    // Route 2 on the pair: this range's owner (0 the prefix, 1 the terminal), or `None`.
    let pair_owner = range.and_then(cluster::range::Job::route2_pair_owner);
    let is_worker = matches!(pass, cluster::Pass::Worker { .. }) || range.is_some();

    let tcp_worker = range.and_then(|range| range.worker);
    let build_prepared = !matches!(pass, cluster::Pass::Worker { .. } | cluster::Pass::Range(_));
    let settings = cluster::tcp::witness_settings();
    let bitwise_slot = replicated.then(crate::tables::trace_builder::BitwiseSlot::default);
    let bitwise_slot = bitwise_slot.as_ref();
    // A pair's machines keep DECODE's columns for the program and BITWISE's for
    // the process ([`BlockAirInputs::with_kept_columns`]).
    let kept = replicated
        .then(|| {
            crate::tables::decode::decoded_for_verifier(
                elf_bytes,
                program,
                &block_format_tag(format),
            )
        })
        .transpose()
        .map_err(|e| Error::ElfLoad(format!("an executable word does not decode: {e}")))?;
    let kept = kept.as_ref();
    let stream_airs = &airs.stream;
    let stream_form = stream_airs.form;
    let gpack_start = gpack::counts();
    crate::alloc_purge::clear_memory_pressure();
    let fills_before = multilinear::records::fills();
    let times_before = multilinear::records::upload_times();
    // Regeneration (`BlockOptions::regen`): its recorder, when phase A can feed
    // it — its chunks generated packed. The disk store's knob, which used to
    // turn it off, refuses the prove when set.
    // A word this build does not read (a typo, or one a change removed)
    // refuses the prove rather than running the default under its name.
    crate::env_words::check_environment().map_err(Error::Prover)?;
    // The constraint-sumcheck probes: measurements, off unless asked (the
    // proof is the same); a word they do not take refuses the prove.
    let cs_probe = multilinear_block::CsProbe::from_values(
        cluster::tcp::setting(multilinear_block::CS_PROBE_ENV).as_deref(),
        cluster::tcp::setting(multilinear_block::MERGE_PROBE_ENV).as_deref(),
    )
    .map_err(Error::Prover)?;
    // Under local lookups, whether phase A's lane runs the local argues: the
    // proof is the same either way; a word it does not take refuses the prove.
    let local_lane = match deviations.local_lane {
        Some(lane) => lane,
        None => local_lane_setting(cluster::tcp::setting(LOCAL_LANE_ENV).as_deref())
            .map_err(Error::Prover)?,
    };
    let local_lane_retry =
        local_lane_retry_setting(std::env::var(LOCAL_LANE_RETRY_ENV).ok().as_deref());
    // Where the in-row side records are walked into: a word it does not take
    // refuses the prove.
    let sides_pinned = crate::tables::trace_builder::inrow_sides_pinned_setting(
        cluster::tcp::setting("LAMBDA_VM_INROW_SIDES_PINNED").as_deref(),
    )
    .map_err(Error::Prover)?;
    eprintln!(
        "★ BLOCK IN-ROW SIDES: {} (LAMBDA_VM_INROW_SIDES_PINNED)",
        if sides_pinned {
            "page-locked (the default)"
        } else {
            "heap (the rollback)"
        }
    );
    // The word families streamed in chunks as the walk fills them, or built
    // at the finish: a word it does not take refuses the prove. The tables
    // are the same either way.
    let word_stream = match deviations.word_stream {
        Some(on) => on,
        None => parse_word_stream(cluster::tcp::setting("LAMBDA_VM_WORD_STREAM").as_deref())?,
    };
    eprintln!(
        "★ BLOCK WORD STREAM: {} (LAMBDA_VM_WORD_STREAM)",
        if word_stream {
            "the word families cut into chunks as the walk fills them, the default"
        } else {
            "off: the finish builds the word families"
        }
    );
    // The streamed word chunks leave the walk in parts where supported.
    // Explicit requests for parts need streaming and dropped ops.
    let word_chunks = match deviations.word_chunks {
        Some(chunks) => Some(chunks),
        None => parse_word_chunks(cluster::tcp::setting("LAMBDA_VM_WORD_CHUNKS").as_deref())?,
    };
    let word_chunks = resolve_word_chunks(word_chunks, word_stream, options.drop_streamed_ops)?;
    if word_stream {
        eprintln!(
            "★ BLOCK WORD CHUNKS: {} (LAMBDA_VM_WORD_CHUNKS)",
            match word_chunks {
                WordChunks::Copy => "copy: each chunk copied out of one list a family",
                WordChunks::Parts =>
                    "part: each chunk handed out as the windows' parts its rows lie in, the default",
            }
        );
    }
    // The serial host work hoisted: a word it does not take refuses the
    // prove. The tables are the same with any part on.
    let host_hoist = match deviations.host_hoist {
        Some(hoist) => hoist,
        None if settings.is_some() => {
            HostHoist::parse(cluster::tcp::setting("LAMBDA_VM_HOST_HOIST").as_deref())?
        }
        None => HostHoist::from_env()?,
    };
    eprintln!(
        "★ BLOCK HOST HOIST: {} (LAMBDA_VM_HOST_HOIST)",
        host_hoist.describe()
    );
    // Stamp the active cuts. The environment defaults to all six parts,
    // and an explicit list can select a subset with the same tables.
    let walk_cuts = match deviations.walk_cuts {
        Some(cuts) => cuts,
        None if settings.is_some() => {
            WalkCuts::parse(cluster::tcp::setting("LAMBDA_VM_WALK_CUTS").as_deref())?
        }
        None => WalkCuts::from_env()?,
    };
    eprintln!(
        "★ BLOCK WALK CUTS: {} (LAMBDA_VM_WALK_CUTS)",
        walk_cuts.describe()
    );
    // The finish's last jobs shortened: a word it does not take refuses the
    // prove. The tables are the same with any part on.
    let finish_early = match deviations.finish_early {
        Some(early) => early,
        None if settings.is_some() => {
            FinishEarly::parse(cluster::tcp::setting("LAMBDA_VM_FINISH_EARLY").as_deref())?
        }
        None => FinishEarly::from_env()?,
    };
    eprintln!(
        "★ BLOCK FINISH EARLY: {} (LAMBDA_VM_FINISH_EARLY)",
        finish_early.describe()
    );
    // The walkers' light walk: a word it does not take refuses the prove.
    let light_walk = parse_light_walk(cluster::tcp::setting("LAMBDA_VM_LIGHT_WALK").as_deref())?;
    eprintln!(
        "★ BLOCK LIGHT WALK: level {light_walk} ({}) (LAMBDA_VM_LIGHT_WALK)",
        match light_walk {
            0 => "the walk before it, the rollback",
            1 => "record mode's cycles walked without their cells",
            _ =>
                "record mode's cycles walked without their cells, each window routed by its walker, the default",
        }
    );
    // A card-rows word the uploads do not take refuses the prove, rather than
    // running as another mode.
    multilinear::gpu::card_rows_refusal().map_err(Error::Prover)?;
    let regen_mode = match options.regen {
        Some(mode) => mode,
        None => regen::regen_mode()?,
    };
    // Under the slot plan no table is dropped: the forced mode is refused here, before any work.
    let regen_off = regen::regen_off(
        regen_mode,
        ROUTE2_SLOT_GROUPS && !replicated && !deviations.regen_under_slots,
    )?;
    let calibrated = !replicated && options.calibrated_memory(format);
    let planned_auto = calibrated
        && regen_mode == regen::RegenMode::Auto
        && deviations.memory_target.is_none()
        && !deviations.hand_off_all;
    let regen_ahead = match deviations.regen_windows {
        Some((streamed, _)) => regen::AheadPolicy::Fixed(streamed),
        None => match (planned_auto, regen::ahead_policy()) {
            (true, regen::AheadPolicy::Adaptive) => regen::AheadPolicy::Fixed(regen::AHEAD_FLOOR),
            (_, policy) => policy,
        },
    };
    let regen_windows = [
        regen_ahead.initial(),
        deviations
            .regen_windows
            .map_or_else(regen::rest_ahead_bytes, |(_, rest)| rest),
    ];
    // A streamed chunk held as its records parks and drops like any chunk,
    // unless records are kept: then it has no recipe and no rank.
    // Live regeneration parks and drops a streamed chunk held as its records
    // like any chunk, phase B rebuilding its packed columns checked by its
    // records' digest; a test may keep such chunks on the host instead.
    let keep_records =
        deviations.records_keep.unwrap_or(false) || (replicated && regen_mode.live());
    let regen_recorder = (!replicated)
        .then(|| regen::recorder(regen_mode, stream_form == TraceForm::Narrow))
        .flatten()
        .map(|recorder| {
            if keep_records {
                recorder.keep_records()
            } else {
                recorder
            }
        })
        .map(std::sync::Arc::new);
    let recorder = regen_recorder.as_deref();
    // Live regeneration's recorder: the rest's tables it can build again are
    // tagged as they are laid out (N3).
    let live_recorder = recorder.filter(|_| regen_mode.live());
    // Under local lookups: where phase A's LOCAL_BYTES tables sit, for live
    // regeneration to name each table it drops by its block index.
    let local_places = LocalPlaces::default();
    // Route 2: each group's commit-time label, set by the packer as it sends
    // the group, read by phase A as it takes it.
    let group_labels = multilinear_block::GroupLabels::default();
    // Live regeneration: phase A drops the streamed chunks the policy moves off
    // the host (`always`: every one). The streamed chunks are placed first, in
    // hand-out order, so the table at block index `t` is the `t`-th chunk
    // handed out when there was one.
    let keep_cells = block_keep_cells()?.filter(|_| !planned_auto);
    let keep_below = block_keep_below()?.filter(|_| !planned_auto);
    let live_regen = regen_recorder
        .as_ref()
        .filter(|_| regen_mode.live())
        .map(|recorder| {
            let recorder = std::sync::Arc::clone(recorder);
            let local_places = local_places.clone();
            // Class 0: the streamed chunks (the replay); class 1: KECCAK_RND's
            // and LT's tables of the rest (the kept lists, N3).
            multilinear_block::BlockRegen::new(
                // Phase A names a table by its place in its own order of
                // tables (`p`); under local lookups each LOCAL_BYTES table sent
                // before it moves that place one past the table's block index
                // `t`, and a LOCAL_BYTES table itself is never dropped
                // ([`LocalPlaces`]). A streamed chunk's rank is its hand-out
                // place, which is its block index unless phase A commits out of
                // hand-out order (KECCAK_RND's own groups:
                // [`Recorder::handout_place_of`], which reads phase A's places).
                std::sync::Arc::new(move |p| {
                    let t = local_places.block_index_of(p)?;
                    recorder
                        .handout_place_of(p, t)
                        .and_then(|r| recorder.chunk_at(r).map(|_| (0, r as u64)))
                        .or_else(|| recorder.rest_at(t).map(|_| (1, t as u64)))
                }),
                &regen_windows,
                regen_mode == regen::RegenMode::Always,
            )
        })
        // Once armed, it drops each table phase B can rebuild only while the
        // policy wants it out, on what the host holds now, and purges the
        // dropped tables' pages so the reading falls
        // ([`multilinear_block::BlockRegen::partial`], [`DropPurges`]).
        .map(|regen| {
            regen
                .partial()
                .keep_cells(keep_cells)
                .keep_below(keep_below)
        });
    if let (Some(regen), Some(pause)) = (&live_regen, deviations.streamed_drop_delay) {
        regen.delay_drops(0, pause);
    }
    // The streamed chunks' regenerator started before phase B, when it is
    // (N4c); phase B takes it, and an error before then closes its window and
    // joins.
    let regen_lead = deviations.regen_lead.unwrap_or_else(regen::regen_lead);
    let early_owned: std::sync::Mutex<Option<regen::EarlyStart>> = std::sync::Mutex::new(None);
    let early_slot = &early_owned;
    let (early_feed, early_recorder) = (live_regen.clone(), regen_recorder.clone());
    // Opened when phase B starts: until then an early start's windows hold
    // only what the host's room allows (N4c).
    let early_gate = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let early_gate_in = std::sync::Arc::clone(&early_gate);
    // Set at the finish's end: until then an early start's window holds only
    // its frontier, so the regenerator does not rebuild beside the finish.
    let early_paced = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let run_airs = &airs.run;
    // The KECCAK_RND tables' AIRs the streamed rest lays them out with while
    // the run's set is built beside them ([`rest_airs_beside`]).
    let rest_keccak_airs = &airs.early;
    // Phase A's commits read the blowup, the fold schedule and the format of
    // the config and nothing else; the full config (its query count reads every
    // shape) is built when the shapes are known, and must agree on those.
    let commit_config = format.chain_config(&[]);
    let cap = commit_config.format.stack;
    let start = Instant::now();
    // A measurement ([`KECCAK_RND_ARRIVALS_ENV`]): when each KECCAK_RND table's
    // operations are all in, as the windows are taken.
    let arrivals =
        parse_keccak_rnd_arrivals(std::env::var(KECCAK_RND_ARRIVALS_ENV).ok().as_deref())?;
    if arrivals {
        crate::tables::trace_builder::keccak_rnd_arrivals::arm(1 << options.keccak_rnd_rows_log2);
    }
    head_log::begin(start, deviations.head_log.unwrap_or_else(head_log::knob));
    if !is_worker {
        set_up_card();
    }
    // A memory log (`BlockOptions::memlog`): its sampler runs until the
    // function returns.
    let logged = options.memlog.then(|| memlog::Ledger::new(start));
    let _sampler = logged.clone().map(memlog::Sampler::start);
    let ledger = logged.as_deref();
    if let Some(ledger) = ledger {
        ledger.thread("prove");
        ledger.pool();
        ledger.line("start");
    }
    // Live regeneration decides at each committed table whether it leaves the
    // host: the `auto` rule against the host's memory target, and a table it
    // would move off the host is dropped if phase B can rebuild it, else
    // stays. Without live regeneration every table is held.
    eprintln!(
        "{}",
        regen::regen_mode_line(
            regen_mode,
            live_regen.is_some(),
            regen_off,
            cluster::tcp::setting("LAMBDA_VM_BLOCK_REGEN").as_deref(),
        )
    );
    let target = deviations.memory_target.unwrap_or_else(memory_target_bytes);
    let (mapped_pool, locked_pool) = if calibrated {
        multilinear::pinned::stats().map_or((0, 0), |stats| (stats.pool_bytes, stats.locked_bytes))
    } else {
        (0, 0)
    };
    let walk_refused = std::sync::atomic::AtomicBool::new(false);
    let walk_refused = &walk_refused;
    let planned_drops = std::sync::atomic::AtomicU64::new(0);
    let planned_drops_at_walk = &planned_drops;
    // The largest host reading the rule decided on, for the BLOCK DROPS line
    // (#1013's `Spill::host_most`).
    let host_most: std::sync::Arc<std::sync::Mutex<Option<HostReading>>> =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    // And what the host really held, with the decisions the real-memory guard
    // alone made ([`auto_wants`]).
    let real_guard = std::sync::Arc::new(RealGuard::default());
    let hand_off_guard = std::sync::Arc::clone(&real_guard);
    // With live regeneration the allocator's two boundary purges wait for the
    // resident set to come within the regeneration window of the pressure line.
    let room = no_disk_room(live_regen.is_some(), target);
    crate::alloc_purge::note_no_disk(room);
    // A tree-drop value the options could not read refuses the prove.
    tree_drop_refusal()?;
    // The host is read at each decision: the `auto` rule decides on it and the
    // purge's pressure is noted from it (`note_pressure_past`).
    // Once live regeneration has armed, its phase-B reserve counts. Partial
    // drops, once armed, weigh what the host holds now, and purge what they
    // dropped.
    let drop_purges = (live_regen.is_some() && !planned_auto)
        .then(|| DropPurges::new(crate::alloc_purge::purge_now));
    let wanted: std::sync::Arc<multilinear_block::SpillWanted> = {
        let host_most = std::sync::Arc::clone(&host_most);
        let real_guard = std::sync::Arc::clone(&real_guard);
        let armed = live_regen.clone();
        let purges = drop_purges.clone();
        let reserve = regen::regen_reserve_bytes();
        let per_g = memory_reserve_per_g();
        std::sync::Arc::new(move |_kept, cells, bytes| {
            if planned_auto {
                return false;
            }
            let reading = HostReading::now();
            {
                let mut most = host_most.lock().unwrap_or_else(|e| e.into_inner());
                if most.is_none_or(|m| reading.bytes() > m.bytes()) {
                    *most = Some(reading);
                }
            }
            note_pressure_past(reading.real_bytes(), target);
            let is_armed = armed.as_ref().is_some_and(|r| r.is_armed());
            let extra = if is_armed { reserve } else { 0 };
            let now = purges.is_some() && is_armed;
            let allocator = now
                .then(crate::alloc_purge::stats)
                .flatten()
                .map(|s| s.resident as u64);
            let host = decision_bytes(&reading, allocator, now);
            let (rule, guard) = auto_wants(&reading, host, now, extra, target, per_g, cells, bytes);
            real_guard.note(reading.real_bytes(), guard && !rule);
            let out = (rule || guard) && !regen_off;
            if out && let Some(purges) = &purges {
                purges.dropped(bytes);
            }
            out
        })
    };
    let spill = live_regen
        .as_ref()
        .map(|regen| multilinear_block::BlockSpill::new(wanted).with_regen(regen.clone()));

    // The streamed finish's byte gate: the rest's tables generated and not yet
    // placed ([`BlockOptions::finish_stream`]).
    let rest_gate = crate::tables::trace_builder::gate::ByteGate::new(
        options.rest_layout_bytes.unwrap_or(usize::MAX),
    )
    .with_build(options.rest_build_bytes);
    let rest_gate = &rest_gate;
    let waits = ProducerWaits::default();
    let waits = &waits;
    let tag = block_format_tag(format);
    crate::block_whir::checked_base(&format.zf.base)?;
    {
        let walkers = match deviations.walkers {
            Some(walkers) => walkers,
            None => block_walkers()?,
        };
        let bitwise_last = deviations.rest_bitwise_last;
        let keccak_rnd_first = keccak_rnd_first_or_default(deviations.keccak_rnd_first);
        let pages_first = pages_first(deviations.pages_first)?;
        let late_first = finish_late_first(deviations.finish_late_first)?;
        if late_first {
            eprintln!(
                "BLOCK FINISH LATE FIRST: the late families' tables start first ({FINISH_LATE_FIRST_ENV})"
            );
        }
        eprintln!(
            "★ BLOCK PAGES FIRST: {} ({PAGES_FIRST_ENV})",
            if pages_first {
                "the page tables handed on right after KECCAK_RND's (the default)"
            } else {
                "AIR order after KECCAK_RND"
            }
        );
        let airs_beside = rest_airs_beside(deviations.rest_airs_beside)?;
        let close_ahead = close_before_bitwise(deviations.close_before_bitwise)?
            .then(|| std::sync::Arc::new(CloseAhead::default()));
        eprintln!(
            "★ BLOCK CLOSE BEFORE BITWISE: {} ({CLOSE_BEFORE_BITWISE_ENV})",
            if close_ahead.is_some() {
                "on (the open group closes as soon as BITWISE alone is left and would not fit it)"
            } else {
                "off (the default; at BITWISE's arrival)"
            }
        );
        #[cfg(test)]
        let misnamed = deviations.rest_airs_beside_misnamed;
        #[cfg(not(test))]
        let misnamed = false;
        eprintln!(
            "★ BLOCK REST AIRS: {} ({REST_AIRS_BESIDE_ENV})",
            if airs_beside {
                "built beside the first KECCAK_RND tables (the default)"
            } else {
                "built before the rest's first table"
            }
        );
        let from_tables = bitwise_from_tables_or_default(deviations.bitwise_from_tables);
        let card_fill = match (
            deviations.card_fill,
            deviations.card_fill_streamed,
            deviations.card_fill_rows,
        ) {
            (Some(keccak_rnd), Some(cpu), rows) => CardFill {
                keccak_rnd,
                cpu,
                rows: rows.unwrap_or(RowFamilies::NONE),
            },
            (keccak_rnd, streamed, rows) => {
                let knob = block_card_fill()?;
                CardFill {
                    keccak_rnd: keccak_rnd.unwrap_or(knob.keccak_rnd),
                    cpu: streamed.unwrap_or(knob.cpu),
                    rows: rows.unwrap_or(knob.rows),
                }
            }
        };
        // KECCAK_RND handed out during the windows: by default where the build
        // cuts it into its tables and the card fills it from its records (as
        // the finish holds them: packed), so the streamed tables take no host
        // layout; built at the finish otherwise; or as asked.
        let can_stream = options.finish_keccak_rnd_chunks
            && options.keccak_rnd_rows_log2 >= 5
            && !deviations.omit_first_keccak_rnd;
        let stream_keccak_rnd = match stream_keccak_rnd_records(deviations.stream_keccak_rnd)? {
            None => can_stream && card_fill.keccak_rnd && options.pack_finished,
            Some(false) => false,
            Some(true) if can_stream => true,
            Some(true) => {
                return Err(Error::Prover(format!(
                    "{STREAM_KECCAK_RND_ENV}=1 needs KECCAK_RND cut into its tables \
                     (finish_keccak_rnd_chunks, at least 2^5 rows) and no first table \
                     omitted (a streamed table lands by its index)"
                )));
            }
        };
        eprintln!(
            "★ BLOCK KECCAK_RND STREAM: {} ({STREAM_KECCAK_RND_ENV})",
            if stream_keccak_rnd {
                "each table handed out during the windows once its operations are in"
            } else {
                "built at the finish"
            }
        );
        let own_groups =
            stream_keccak_rnd && own_keccak_rnd_groups(deviations.keccak_rnd_own_groups)?;
        if stream_keccak_rnd {
            eprintln!(
                "★ BLOCK KECCAK_RND GROUPS: {} ({KECCAK_RND_OWN_GROUPS_ENV})",
                if own_groups {
                    "the streamed tables packed in groups of their own (the default)"
                } else {
                    "the streamed tables packed among the other chunks"
                }
            );
        }
        if let (true, Some(recorder)) = (own_groups, recorder) {
            recorder.commits_out_of_order();
        }
        // The streamed chunks held as records ([`records_admission`]):
        // G-pack's narrow chunks only, from a build that drops its streamed
        // ops, with live regeneration to drop them (or kept on purpose),
        // admitted while the host has room for them by the purge rule's own
        // test (its resident set, the chunk and the regeneration window's
        // ceiling under the pressure line) and live regeneration has not
        // armed. Once a chunk is refused, every later one is filled on the
        // host: what is never dropped is a prefix admitted with room.
        let admission = records_admission(
            card_fill.streamed(),
            options.drop_streamed_ops && stream_form == TraceForm::Narrow,
            keep_records,
            live_regen.is_some(),
        );
        let records_room = admission.is_ok().then(|| match &deviations.records_room {
            Some(room) => std::sync::Arc::clone(room),
            None => {
                let line = if planned_auto {
                    Some(crate::alloc_purge::NoDisk {
                        line: target,
                        headroom: regen_windows[0].saturating_add(regen_windows[1]),
                    })
                } else {
                    no_disk_room(true, target)
                };
                let armed = live_regen.clone();
                std::sync::Arc::new(move |bytes: usize| {
                    !armed.as_ref().is_some_and(|regen| regen.is_armed())
                        && crate::alloc_purge::has_room(
                            line,
                            crate::lfm::program_budget::resident_bytes()
                                .map(|resident| resident.saturating_add(bytes as u64)),
                        )
                }) as crate::tables::trace_builder::RecordsRoom
            }
        });
        eprintln!(
            "BLOCK CARD FILL: families {} · streamed chunks as records: {}",
            card_fill.name(),
            admission.err().unwrap_or("while the host has room")
        );
        // Record mode: the fast engine writes the walk's history, the walkers
        // read it.
        let (kind, history) = exec_mode(walkers)?;
        let history_check = exec_history_check()?;
        if range.is_some() && (!history || walkers == 0 || history_check > 0) {
            return Err(Error::Prover(
                "range builds require history walkers without prefix rechecks".into(),
            ));
        }
        let shadow_every = if kind == EngineKind::Fast {
            ShadowCheck::every_from_value(cluster::tcp::setting("LAMBDA_VM_EXEC_SHADOW").as_deref())
                .map_err(Error::Execution)?
        } else {
            None
        };
        // The lean stream: asked for, refused, never degraded, where it does
        // not run; unset, on wherever it runs (the default).
        let asked = match deviations.exec_stream_lean {
            Some(on) => Some(on),
            None => parse_exec_stream(cluster::tcp::setting(EXEC_STREAM_ENV).as_deref())?,
        };
        let lean_stream = if asked == Some(false) {
            false
        } else {
            let shadow = shadow_every.is_some();
            let fits = refuse_lean_stream(history, light_walk, shadow, history_check);
            resolve_exec_stream(asked, fits)?
        };
        // The walkers' window buffers under the lean stream come from the
        // page-locked pool as the executor's would.
        let lean_pooled = lean_stream && pool_exec_logs() && multilinear::pinned::ready();
        eprintln!(
            "★ BLOCK EXEC STREAM: {} ({EXEC_STREAM_ENV})",
            if lean_stream {
                if lean_pooled {
                    "lean: the walkers re-run each window from its access records, its logs into the page-locked pool"
                } else {
                    "lean: the walkers re-run each window from its access records"
                }
            } else {
                "full: the executor writes the logs"
            }
        );
        // ★ The early statement ([`early_statement`]): asked by a caller that
        // can use it, and only where the rest is laid out off the packer's
        // thread (the streamed finish states its rows there).
        // A cluster run publishes the coordinator's statement after replica admission.
        // Route 2: the early statement replays the packer's slot machine too
        // ([`PackPlan::with_slot`]).
        let early_to = early_statement_to
            .filter(|_| matches!(pass, cluster::Pass::Local) && options.layout_workers != 0);
        let early_on = early_to.is_some();
        let early_fault = early_fault();
        let (early_streamed_tx, early_streamed_rx) = match early_on {
            true => {
                let (t, r) = std::sync::mpsc::sync_channel::<EarlyStreamed>(1);
                (Some(t), Some(r))
            }
            false => (None, None),
        };
        let (early_rest_tx, early_rest_rx) = match early_on {
            true => {
                let (t, r) = std::sync::mpsc::sync_channel::<EarlyRest>(1);
                (Some(t), Some(r))
            }
            false => (None, None),
        };
        let early_plan = early_on.then(|| {
            let plan = PackPlan::new(
                cap,
                format.group_polys,
                format.max_groups,
                format.local_lookups(),
                own_groups,
            );
            if ROUTE2_SLOT_GROUPS && packing == SlotPacking::Plan {
                plan.with_slot()
            } else {
                plan
            }
        });
        let (block, built, laid, executed, early_outcome) = std::thread::scope(|scope| {
            use std::sync::atomic::Ordering::Relaxed;
            // The early statement's thread, beside the layout's.
            let early = match (early_to, early_streamed_rx, early_rest_rx, early_plan) {
                (Some(observer), Some(streamed), Some(rest), Some(early_plan)) => {
                    let input = EarlyIn {
                        streamed,
                        rest,
                        run_airs,
                        format,
                        commit_config: &commit_config,
                        deviations,
                        plan: early_plan,
                        observer,
                        start,
                        fault: early_fault,
                    };
                    std::thread::Builder::new()
                        .name("early-statement".into())
                        .spawn_scoped(scope, move || early_statement(input))
                        .ok()
                }
                _ => None,
            };
            // The executor, a window at a time, two windows ahead of the walk;
            // with walkers, each window with the memory at its start.
            // The logs shared between the walk and the card fill.
            let (ltx, lrx) = std::sync::mpsc::sync_channel::<parallel::ExecWindow>(2);
            let executor = scope.spawn(move || -> Result<(f64, ExecutorStamps), Error> {
                if let Some(ledger) = ledger {
                    ledger.thread("executor");
                }
                let mut own = ExecutorStamps {
                    started: start.elapsed().as_secs_f64(),
                    ..ExecutorStamps::default()
                };
                let t = Instant::now();
                let failed =
                    |e: executor::vm::execution::ExecutorError| Error::Execution(format!("{e}"));
                // A range with windows before its own runs them by the
                // checkpoint pass ([`Engine::advance_stamps`]): the machine
                // state and each word's last-access timestamp, no records
                // (nothing of those windows is sent to a walker).
                let mut pass = lean_stream && range.is_some_and(|range| range.id > 0);
                // The interpreter ([`exec_mode`]), and on the fast one the
                // sampled re-execution by the reference
                // (`LAMBDA_VM_EXEC_SHADOW`). The history keeps a timestamp
                // an aligned word: what the word walk reads.
                // The pass is translated wherever it can be; the lean stream
                // as `LAMBDA_VM_EXEC_AOT` says, as in [`Engine::new`].
                let translate_lean = executor::vm::engine::lean_stream_translated();
                let start_engine = |pass: bool| -> Result<Engine, Error> {
                    let inputs = private_inputs.to_vec();
                    let mut executor = if pass {
                        Engine::with_checkpoint_pass(kind, program, inputs, translate_lean)
                    } else {
                        Engine::new(kind, program, inputs)
                    }
                    .map_err(failed)?;
                    if history {
                        executor.enable_word_history().map_err(failed)?;
                        if lean_stream {
                            executor.enable_lean_stream().map_err(failed)?;
                        }
                    }
                    Ok(executor)
                };
                let mut executor = start_engine(pass)?;
                let mut pass_logged = false;
                let mut shadow = shadow_every
                    .map(|every| ShadowCheck::new(program, every))
                    .transpose()
                    .map_err(failed)?;
                own.setup = t.elapsed().as_secs_f64();
                eprintln!(
                    "BLOCK EXECUTOR ENGINE: {} · shadow check {} · log buffers fresh · history {}",
                    kind.name(),
                    shadow_every.map_or("off".to_string(), |n| format!("every {n} windows")),
                    if history {
                        format!("written (re-walk every {history_check} windows, 0 none)")
                    } else {
                        "off".to_string()
                    },
                );
                // Window-start snapshots for the walkers; none in record mode.
                let snapshots = walkers > 0 && !history;
                let mut at_start = snapshots.then(|| executor.snapshot());
                let mut cycles = 0u64;
                // The window's buffer capacity, and whether each next one
                // comes from the page-locked pool (`LAMBDA_VM_POOL_EXEC_LOGS`).
                let log_capacity = executor::vm::fast::log_window_capacity(window);
                // Under the lean stream the walkers write the logs, into the
                // pool when it is on ([`WindowedTraceBuilder::lean_stream`]).
                own.logs_pooled = if lean_stream {
                    lean_pooled
                } else {
                    pool_exec_logs() && kind == EngineKind::Fast && multilinear::pinned::ready()
                };
                own.lean = lean_stream;
                // The pad probe's executor part: dead bytes a cycle into a
                // buffer reused window after window (0: none).
                let pad = exec_pad_probe().map_err(Error::Prover)?;
                let pad_bytes = pad.executor;
                if pad.executor > 0 || pad.walker > 0 {
                    eprintln!(
                        "★ BLOCK PAD PROBE: executor {} · each walker {} dead bytes a cycle, the walkers' {} \
                         (LAMBDA_VM_EXEC_PAD_PROBE)",
                        pad.executor,
                        pad.walker,
                        if pad.walker_reads { "read" } else { "written" }
                    );
                }
                let mut pad_buf: Vec<u8> = Vec::new();
                let mut pad_secs = 0.0;
                let usage_before = ThreadUsage::now();
                if let Some(range) = range {
                    range.clock.mark("execute-start");
                }
                loop {
                    // The range's first window, read once a window: every
                    // decision below compares this window with it.
                    let mut first = usize::MAX;
                    if let Some(range) = range {
                        range.check_cancelled()?;
                        if own.windows >= range.end_at(own.windows)? {
                            break;
                        }
                        first = range.first_at(own.windows)?;
                        if first != usize::MAX && first > 0 && own.windows == first {
                            range.clock.mark("execute-prefix-done");
                        }
                    }
                    if let Some(worker) = tcp_worker {
                        worker.check_cancelled()?;
                    }
                    let t = Instant::now();
                    if own.logs_pooled && !lean_stream {
                        // Taken when this window is handed out, as the next
                        // window's buffer; a buffer of another capacity is
                        // never taken (and freed).
                        executor.recycle(pooled_log_buffer(log_capacity));
                    }
                    // A sampled window's start, for the shadow check.
                    let sampled = match &shadow {
                        Some(check) if check.samples(own.windows) => Some(WindowStart {
                            window: own.windows,
                            first_cycle: cycles,
                            pc: executor.pc(),
                            registers: executor.registers(),
                            memory: match &at_start {
                                Some(snapshot) => snapshot.clone(),
                                None => executor.snapshot(),
                            },
                            public_output: executor.public_output().to_vec(),
                        }),
                        _ => None,
                    };
                    // Record mode's check: a re-walked window's start memory.
                    let check_start = (history
                        && history_check > 0
                        && own.windows.is_multiple_of(history_check))
                    .then(|| executor.snapshot());
                    let by_pass = pass && range.is_some() && own.windows < first;
                    // `ran`: the window executed.
                    let (logs, ran) = if by_pass {
                        let ran = executor.advance_stamps(window).map_err(failed)?;
                        if !pass_logged {
                            pass_logged = true;
                            let (lean, pass) = executor.translated_images();
                            let engine = |bytes: usize| match bytes {
                                0 => "the interpreter".to_string(),
                                n => format!("translated ({n} native code bytes)"),
                            };
                            eprintln!(
                                "BLOCK EXECUTOR CHECKPOINT PASS: the windows before the range · pass {} · lean stream {}",
                                engine(pass),
                                engine(lean)
                            );
                        }
                        if executor.pc() == 0 {
                            // The block halts before the range: a range
                            // before the last ends here, as on the lean
                            // stream; the last owns the halting window and
                            // needs its records, so it runs the block again
                            // from cycle 0 on the lean stream alone.
                            if !terminal {
                                break;
                            }
                            eprintln!(
                                "BLOCK EXECUTOR CHECKPOINT PASS: the block halts before the range; the lean stream again from cycle 0"
                            );
                            pass = false;
                            executor = start_engine(false)?;
                            own.windows = 0;
                            own.cycles = 0;
                            cycles = 0;
                            continue;
                        }
                        let history = executor::vm::history::WindowHistory {
                            words: true,
                            lean: true,
                            cycles: ran,
                            ..Default::default()
                        };
                        (
                            (ran > 0).then(|| (Vec::new(), Some(history))),
                            Instant::now(),
                        )
                    } else if lean_stream {
                        // No logs: the window's walker re-runs it.
                        let window = executor.resume_word_lean(window).map_err(failed)?;
                        (
                            window.map(|(_, h)| (Vec::new(), Some(h))),
                            Instant::now(),
                        )
                    } else if history {
                        let window = executor.resume_word_history(window).map_err(failed)?;
                        (window.map(|(logs, h)| (logs, Some(h))), Instant::now())
                    } else {
                        let logs = executor.resume_owned(window).map_err(failed)?;
                        (logs.map(|logs| (logs, None)), Instant::now())
                    };
                    own.run += (ran - t).as_secs_f64();
                    #[cfg_attr(not(test), allow(unused_mut))]
                    let Some((mut logs, mut window_history)) = logs else {
                        break;
                    };
                    let window_cycles = match &window_history {
                        Some(h) if h.lean => h.cycles,
                        _ => logs.len(),
                    };
                    if pad_bytes > 0 {
                        let t = Instant::now();
                        pad_write(&mut pad_buf, 0, window_cycles, pad_bytes, cycles);
                        pad_secs += t.elapsed().as_secs_f64();
                    }
                    let first_cycle = cycles;
                    cycles += window_cycles as u64;
                    crate::alloc_purge::note_job_cycles(cycles);
                    // Both modeled paths grow with the workload. If the
                    // prefix already exceeds the budget, stop before the
                    // rest of the walk can materialize its traces.
                    if planned_auto && own.windows.is_multiple_of(16) {
                        let rss = crate::lfm::program_budget::resident_bytes().unwrap_or(0);
                        let workspace = regen::memory_workspace_bytes(cycles, regen_windows);
                        let memory = regen::MemoryPlan::new(
                            cycles, mapped_pool, locked_pool, rss, workspace, target,
                        );
                        let memory = if regen_off { memory.held() } else { memory };
                        if let Err(error) = memory.check_target(target) {
                            walk_refused.store(true, std::sync::atomic::Ordering::Release);
                            let g = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
                            eprintln!(
                                "BLOCK MEMORY PLAN: during walk · target {:.2} GiB · rss {:.2} GiB · \
                                 estimate {:.2} GiB · full regeneration {:.2} GiB · {cycles} cycles known",
                                g(target), g(rss), g(memory.floor()), g(memory.full_regen),
                            );
                            return Err(error);
                        }
                    }
                    own.cycles += window_cycles as u64;
                    own.log_bytes +=
                        (logs.len() * std::mem::size_of::<executor::vm::logs::Log>()) as u64;
                    own.history_bytes += window_history
                        .as_ref()
                        .map_or(0, |h| h.written_bytes() as u64);
                    if !lean_stream {
                        own.note_logs(&logs, logs.capacity());
                    }
                    if let Some(check) = &mut shadow {
                        if let Some(start) = sampled {
                            check.submit(start, &logs, executor.pc(), executor.registers());
                        }
                        if let Some(mismatch) = check.failure() {
                            return Err(Error::Execution(mismatch));
                        }
                    }
                    if let Some(range) = range {
                        let halts = executor.pc() == 0;
                        let owns = own.windows >= first;
                        own.windows += 1;
                        if halts && !terminal {
                            break;
                        }
                        // A pass window has no records: never sent (it
                        // never halts here, see above, and never owns).
                        if by_pass || (!owns && !halts) {
                            continue;
                        }
                        own.windows -= 1;
                        #[cfg(test)]
                        if range.worker.is_some() && own.windows == first {
                            cluster::tcp::fault_pause("range-build");
                            cluster::range::tamper_boundary(&mut logs, &mut window_history);
                        }
                        range.note_window(first_cycle as usize, cycles as usize);
                        if halts {
                            range.note_output(executor.public_output());
                        }
                    }
                    let next = snapshots.then(|| executor.snapshot());
                    let start = std::mem::replace(&mut at_start, next);
                    // Record mode's last window carries the run's end.
                    let end = (history && executor.pc() == 0)
                        .then(|| {
                            executor
                                .take_word_history_final()
                                .map(parallel::RunEnd::boxed_words)
                        })
                        .flatten();
                    let logs = std::sync::Arc::new(logs);
                    own.windows += 1;
                    own.handoff += ran.elapsed().as_secs_f64();
                    if let Some(ledger) = ledger {
                        // The executor keeps a window of logs of its own;
                        // under the lean stream its walker writes them (the
                        // walk takes a window's logs off as it absorbs it).
                        let bytes = if lean_stream {
                            window_cycles * std::mem::size_of::<executor::vm::logs::Log>()
                        } else {
                            memlog::logs_bytes(&logs)
                        };
                        ledger.logs.fetch_add(bytes, Relaxed);
                        ledger
                            .exec
                            .store(executor.heap_bytes() + bytes, Relaxed);
                    }
                    let t = Instant::now();
                    let sent_window = parallel::ExecWindow {
                        logs,
                        start: if history { check_start } else { start },
                        history: window_history.map(Box::new),
                        last: end,
                    };
                    if ltx.send(sent_window).is_err() {
                        break;
                    }
                    ProducerWaits::add(&waits.executor_send, t);
                }
                let executed = start.elapsed().as_secs_f64();
                if let Some(range) = range {
                    range.clock.mark("execute-range-done");
                }
                own.usage = usage_before
                    .zip(ThreadUsage::now())
                    .map(|(before, after)| after.since(before));
                own.pad = (pad_bytes > 0).then_some((pad_bytes, pad_secs));
                drop(executor);
                if let Some(check) = shadow {
                    let counts = check.finish().map_err(Error::Execution)?;
                    eprintln!(
                        "BLOCK EXECUTOR SHADOW: {} windows re-executed and equal · {} skipped (the check busy)",
                        counts.checked, counts.skipped
                    );
                }
                if let Some(ledger) = ledger {
                    ledger.exec.store(0, Relaxed);
                    ledger.line("executor done");
                }
                Ok((executed, own))
            });
            let (btx, brx) = std::sync::mpsc::sync_channel::<Built>(64);
            let finish_ledger = logged.clone();
            let walk_spill = spill.clone();
            let builder = scope.spawn(move || cluster::tcp::with_settings(settings, || -> Result<BuilderReport, Error> {
                if let Some(ledger) = ledger {
                    ledger.thread("builder");
                }
                let mut builder = WindowedTraceBuilder::new_for_range(
                    program,
                    private_inputs,
                    &options.max_rows,
                    host_hoist,
                    !terminal,
                )?
                .finish_early(finish_early)
                .trace_seed(stream_airs.trace_seed);
                if stream_keccak_rnd {
                    // Checked above: KECCAK_RND is cut into its tables.
                    builder = builder.keccak_rnd_chunks(1usize << options.keccak_rnd_rows_log2)?;
                } else if options.finish_keccak_rnd_chunks && options.keccak_rnd_rows_log2 >= 5 {
                    builder = builder
                        .keccak_rnd_chunks_at_finish(1usize << options.keccak_rnd_rows_log2)?;
                }
                if options.finish_cuts {
                    builder = builder.cuts_at_finish(
                        1usize << options.keccak_rows_log2,
                        1usize << options.ecdas_rows_log2,
                        1usize << options.copy_rows_log2,
                    )?;
                }
                if options.pack_finished {
                    builder = builder.pack_finished_tables();
                    if options.gpack {
                        builder = builder.generate_packed();
                    }
                }
                if let Some(on) = deviations.handout_count_thread {
                    builder = builder.count_handout_on_thread(on);
                }
                if let Some((rows, tables)) = deviations.field_call_cap {
                    builder = builder.field_call_cap(rows, tables);
                }
                if let Some((call_rows, call_tables, step_tables)) = deviations.bn254_cap {
                    builder = builder.bn254_cap(call_rows, call_tables, step_tables);
                }
                if let Some(rows) = deviations.bn254_steps_cut {
                    builder = builder.bn254_steps_cut(rows)?;
                }
                if let Some(rows) = deviations.blake2b_round_cut {
                    builder = builder.blake2b_round_cut(rows)?;
                }
                if let Some(bytes) = deviations.blake2b_admission_target {
                    builder = builder.blake2b_admission_target(bytes);
                }
                if options.drop_streamed_ops {
                    builder = builder.drop_streamed_ops()?;
                }
                // LT's memory comparisons merged with their neighbours instead
                // of the map's rows ([`WindowedTraceBuilder::lt_merge`]).
                builder = builder.lt_merge();
                builder = builder.p4_rows_on_pool().p4_lookups_direct();
                if bitwise_last {
                    builder = builder.rest_bitwise_last();
                }
                if from_tables {
                    builder = builder.bitwise_from_tables();
                }
                if keccak_rnd_first {
                    builder = builder.keccak_rnd_first();
                }
                if pages_first {
                    builder = builder.pages_first();
                }
                if late_first {
                    builder = builder.late_rows_first();
                }
                builder = builder.slide_rest();
                builder = builder.keccak_rnd_form(format.keccak_rnd);
                builder = builder.ecdas_form(format.ecdas);
                builder = builder.page_run_log2(format.page_run_log2)?;
                if word_stream {
                    builder = builder.stream_word_tables()?;
                    if word_chunks == WordChunks::Parts {
                        builder = builder.word_chunks_in_place()?;
                    }
                }
                if card_fill.keccak_rnd {
                    builder = builder.card_fill_keccak_rnd();
                    // The finish holds its KECCAK_RND tables as records only
                    // when it packs them; the streamed ones follow it.
                    if stream_keccak_rnd && options.pack_finished {
                        builder = builder.stream_keccak_rnd_records()?;
                    }
                    #[cfg(test)]
                    if deviations.card_fill_records_fault > 0 {
                        builder =
                            builder.card_fill_records_fault(deviations.card_fill_records_fault);
                    }
                }
                if let Some(room) = records_room.clone() {
                    builder = builder.card_fill_streamed(room, card_fill.cpu)?;
                    if card_fill.rows.any() {
                        builder = builder.card_fill_streamed_rows(card_fill.rows)?;
                    }
                    #[cfg(test)]
                    if deviations.card_fill_streamed_fault > 0 {
                        builder =
                            builder.card_fill_streamed_fault(deviations.card_fill_streamed_fault);
                    }
                }
                builder = builder.light_walk(light_walk)?.walk_cuts(walk_cuts)?;
                if lean_stream {
                    let replay = executor::vm::fast::Replay::new(program)
                        .map_err(|e| Error::Execution(format!("{e}")))?;
                    builder = builder.lean_stream(std::sync::Arc::new(replay), lean_pooled)?;
                }
                if let Some(ledger) = ledger {
                    ledger.image.store(builder.image_bytes(), Relaxed);
                    ledger.line("builder created");
                }
                let setup = builder.setup_stamps();
                eprintln!(
                    "BLOCK BUILDER: ready at {:.2}s · image and memory state {:.2}s · decode table {:.2}s · DECODE's trace generated on a thread of its own · of the image's, the memory state mapped in {:.3}s",
                    start.elapsed().as_secs_f64(),
                    setup.image,
                    setup.decode,
                    setup.state,
                );
                let mut streamed = 0usize;
                // The walk on its own thread, doing nothing but walk; this
                // thread appends each walked window, routes it and hands its
                // chunks out as jobs (the layout thread generates them).
                let last = if walkers > 0 {
                    // The windows walked from their entries on `walkers`
                    // threads, absorbed here in order as below.
                    // This thread's wait for the next window in order: from
                    // the walk's start to the first window, then between
                    // windows (the `accumulator recv-wait` term).
                    let mut idle_from = Instant::now();
                    let report = parallel::walk_windows_with(
                        &mut builder,
                        lrx,
                        walkers,
                        history.then_some(history_check),
                        range.map(cluster::range::Job::terminal),
                        |accumulator, walked, states| {
                            ProducerWaits::add(&waits.accumulator_recv, idle_from);
                            // The walked windows wait in the walk's reorder
                            // buffer, not on a channel: no `walked` term.
                            if let Some(ledger) = ledger {
                                ledger.walk.store(states, Relaxed);
                                ledger.logs.fetch_sub(
                                    walked.cycles() * size_of::<executor::vm::logs::Log>(),
                                    Relaxed,
                                );
                            }
                            // A field-call kind over its cap stops the run here.
                            let jobs = match recorder {
                                Some(recorder) => {
                                    let (jobs, added) = accumulator.absorb_counted(walked)?;
                                    recorder.window(added, &jobs);
                                    jobs
                                }
                                None => accumulator.absorb(walked)?,
                            };
                            for job in jobs {
                                streamed += 1;
                                if let Some(ledger) = ledger {
                                    ledger.jobs.fetch_add(job.op_bytes(), Relaxed);
                                }
                                head_log::chunk_handed(
                                    streamed - 1,
                                    stream_base(job.table),
                                    job.index,
                                    job.op_count(),
                                );
                                let t = Instant::now();
                                if btx.send(Built::Job(Box::new(job))).is_err() {
                                    return Err(Error::Prover("the layout thread stopped".into()));
                                }
                                ProducerWaits::add(&waits.accumulator_send, t);
                            }
                            if let Some(ledger) = ledger {
                                ledger.builder.store(accumulator.held_bytes(), Relaxed);
                            }
                            idle_from = Instant::now();
                            Ok(())
                        },
                    )?;
                    if let Some(ledger) = ledger {
                        // The window states are gone; the walk's state is the
                        // finish's, as on one walker.
                        ledger.walk.store(builder.state_bytes(), Relaxed);
                    }
                    let (recv, send) = report.producer_waits();
                    ProducerWaits::add_duration(&waits.walker_recv, std::time::Duration::from_secs_f64(recv));
                    ProducerWaits::add_duration(&waits.walker_send, std::time::Duration::from_secs_f64(send));
                    eprintln!("{}", report.line());
                    report.last
                } else {
                    let (mut walker, mut accumulator) = builder.split();
                    std::thread::scope(|inner| -> Result<Vec<executor::vm::logs::Log>, Error> {
                        let (wtx, wrx) = std::sync::mpsc::sync_channel(2);
                        let walking = inner.spawn(move || -> Result<_, Error> {
                            if let Some(ledger) = ledger {
                                ledger.thread("walker");
                            }
                            // One window held back: only the run's last window
                            // is `finish`'s, and it is the last only once the
                            // executor stops.
                            let mut held: Option<std::sync::Arc<Vec<executor::vm::logs::Log>>> =
                                None;
                            loop {
                                let t = Instant::now();
                                let Ok(parallel::ExecWindow { logs, .. }) = lrx.recv() else {
                                    break;
                                };
                                ProducerWaits::add(&waits.walker_recv, t);
                                if let Some(w) = held.replace(logs) {
                                    let bytes = memlog::logs_bytes(&w);
                                    // The logs go with the window when the
                                    // card fills its CPU chunks from them.
                                    let walked = walker.walk_owned(w)?;
                                    if let Some(ledger) = ledger {
                                        ledger.walk.store(walker.state_bytes(), Relaxed);
                                        ledger.logs.fetch_sub(bytes, Relaxed);
                                        ledger.walked.fetch_add(walked.heap_bytes(), Relaxed);
                                    }
                                    let t = Instant::now();
                                    if wtx.send(walked).is_err() {
                                        break;
                                    }
                                    ProducerWaits::add(&waits.walker_send, t);
                                }
                            }
                            held.map(|last| {
                                std::sync::Arc::try_unwrap(last).unwrap_or_else(|last| (*last).clone())
                            })
                            .ok_or_else(|| {
                                Error::Execution("the run executed no cycle".to_string())
                            })
                        });
                        loop {
                            let t = Instant::now();
                            let Ok(walked) = wrx.recv() else {
                                break;
                            };
                            ProducerWaits::add(&waits.accumulator_recv, t);
                            if let Some(ledger) = ledger {
                                ledger.walked.fetch_sub(walked.heap_bytes(), Relaxed);
                            }
                            // A recorder notes each chunk before it goes, so the
                            // layout's digest finds its recipe.
                            // A field-call kind over its cap stops the run here.
                            let jobs = match recorder {
                                Some(recorder) => {
                                    let (jobs, added) = accumulator.absorb_counted(walked)?;
                                    recorder.window(added, &jobs);
                                    jobs
                                }
                                None => accumulator.absorb(walked)?,
                            };
                            for job in jobs {
                                streamed += 1;
                                if let Some(ledger) = ledger {
                                    ledger.jobs.fetch_add(job.op_bytes(), Relaxed);
                                }
                                head_log::chunk_handed(
                                    streamed - 1,
                                    stream_base(job.table),
                                    job.index,
                                    job.op_count(),
                                );
                                let t = Instant::now();
                                if btx.send(Built::Job(Box::new(job))).is_err() {
                                    return Err(Error::Prover("the layout thread stopped".into()));
                                }
                                ProducerWaits::add(&waits.accumulator_send, t);
                            }
                            if let Some(ledger) = ledger {
                                ledger.builder.store(accumulator.held_bytes(), Relaxed);
                            }
                        }
                        walking
                            .join()
                            .map_err(|_| Error::Prover("the block's walker panicked".into()))?
                    })?
                };
                if walk_refused.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(Error::Prover("the memory plan stopped the initial walk".into()));
                }
                // The hand-out's counting thread, if it ran, done counting and
                // its counts the builder's: the windows end with it, as they
                // end with the count on the accumulator's thread.
                builder.join_handout_count()?;
                if let Some(range) = range {
                    range.check_cancelled()?;
                    builder.range_start(range.actual_start());
                }
                let windows_done = start.elapsed().as_secs_f64();
                let window_stamps = builder.stamps();
                if let Some(ledger) = ledger {
                    ledger.line("windows walked");
                    ledger.parts("builder", builder.heap_parts());
                    ledger.largest("builder", builder.largest_parts());
                }
                // The input's workload becomes known from the initial walk.
                // Decide before laying out the finish or starting a replay.
                let cycles = (window_stamps.windows as u64).saturating_mul(window as u64);
                if calibrated {
                    // The finish still owns the last window, whose allocation
                    // needs room even when its trace is shorter than a window.
                    let cycles = cycles.saturating_add(window as u64);
                    let reading = HostReading::now();
                    let workspace = regen::memory_workspace_bytes(cycles, regen_windows);
                    let memory = regen::MemoryPlan::new(
                        cycles, mapped_pool, locked_pool, reading.raw_hwm, workspace, target,
                    );
                    let memory = if regen_off { memory.held() } else { memory };
                    let g = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
                    let floor = memory.floor();
                    let selected = if planned_auto && memory.drop_bytes > 0 {
                        target
                    } else {
                        memory.hold
                    };
                    eprintln!(
                        "BLOCK MEMORY PLAN: target {:.2} GiB · pool {:.2} GiB ({:.2} locked) · walked peak {:.2} GiB · \
                         hold {:.2} GiB · full regeneration {:.2} GiB · floor {:.2} GiB · \
                         regeneration workspace {:.2} GiB · estimate {:.2} GiB · drop budget {:.2} GiB · {cycles} cycles",
                        g(target), g(mapped_pool), g(locked_pool), g(reading.raw_hwm), g(memory.hold), g(memory.full_regen),
                        g(floor), g(memory.regen_workspace), g(selected),
                        g(if planned_auto { memory.drop_bytes } else { 0 }),
                    );
                    if planned_auto {
                        memory.check_target(target)?;
                        if let Some(spill) = &walk_spill {
                            planned_drops_at_walk.store(memory.drop_bytes, Relaxed);
                            spill.plan_drops(memory.drop_bytes);
                        }
                    }
                }
                if regen_off && !planned_auto {
                    // The memory plan does not run here and no table may leave the host: the block
                    // goes on, and the log says what it may take.
                    let reading = HostReading::now();
                    let need = hand_off_need(reading.hwm, cycles, target)
                        .max(real_hand_off_need(reading.raw_hwm, target));
                    if need > 0 {
                        let forecast = pressure_line(target).saturating_add(need);
                        eprintln!("{}", regen::uncovered_line(forecast, target));
                    }
                }
                if let Some(spill) = walk_spill.as_ref().filter(|_| !planned_auto && !regen_off) {
                    let reading = HostReading::now();
                    let hwm = reading.hwm;
                    let forecast = hand_off_need(hwm, cycles, target);
                    let real = real_hand_off_need(reading.raw_hwm, target);
                    hand_off_guard.note(reading.real_bytes(), real > 0 && forecast == 0);
                    let need = if deviations.hand_off_all {
                        u64::MAX
                    } else {
                        forecast.max(real)
                    };
                    if need > 0 {
                        crate::alloc_purge::note_memory_pressure();
                        let armed = spill.hand_off(need);
                        let g = |b: u64| b as f64 / (1u64 << 30) as f64;
                        let really = if reading.raw_hwm > hwm {
                            format!(" (really {:.2} GiB, the page-locked pool counted)", g(reading.raw_hwm))
                        } else {
                            String::new()
                        };
                        eprintln!(
                            "BLOCK HAND-OFF: at the walk's end ({windows_done:.2} s), VmHWM {:.2} GiB{really} + \
                             {:.2} for {:.1} M cycles walked is past {:.2} GiB ({}/{} of the target) by {} · \
                             live regeneration armed: {}",
                            g(hwm),
                            FINISH_GROWTH_PER_CYCLE * cycles as f64 / (1u64 << 30) as f64,
                            cycles as f64 / 1e6,
                            g(pressure_line(target)),
                            PRESSURE_SHARE.0,
                            PRESSURE_SHARE.1,
                            if need == u64::MAX {
                                "everything (a test's deviation)".to_string()
                            } else {
                                format!("{:.2} GiB", g(need))
                            },
                            if armed { "yes" } else { "no" },
                        );
                    }
                }
                // Partial drops: the last drop-back is past, so every table's
                // fate is known as phase A commits it from here, and the early
                // regenerator may start.
                if let Some(regen) = walk_spill.as_ref().and_then(|spill| spill.regen.as_ref()) {
                    regen.settle();
                }
                // The table phase's marks, for `finish` alone.
                crate::tables::trace_builder::build_stamps::start();
                if let Some(ledger) = finish_ledger {
                    crate::tables::trace_builder::build_stamps::set_hook(Some(
                        std::sync::Arc::new(move |label: &str| {
                            ledger.line(&format!("finish {label}"))
                        }),
                    ));
                }
                // The rest streamed: the header to the layout thread first,
                // then each table as its wave is built, under the byte gate.
                let streams = options.rest_streams() && !deviations.omit_first_keccak_rnd;
                if streams {
                    let keep = live_recorder.is_some();
                    // The streamed chunks' regenerator: its thread waits
                    // for every streamed chunk's fate and starts it then; the
                    // rest's starts with phase B, from its final drops.
                    let start_early = || {
                        if let (Some(feed), Some(recorder)) = (&early_feed, &early_recorder) {
                            let early = regen::EarlyStart::spawn(
                                feed.clone(),
                                std::sync::Arc::clone(recorder),
                                regen::LiveArgs {
                                    elf_bytes: elf_bytes.to_vec(),
                                    private_input: private_inputs.to_vec(),
                                    max_rows: options.max_rows.clone(),
                                    window_cycles: window,
                                    form: stream_form,
                                    faults: deviations.regen_faults,
                                    policy: regen_ahead,
                                },
                                std::sync::Arc::clone(&early_gate_in),
                                std::sync::Arc::clone(&early_paced),
                            );
                            *early_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(early);
                        }
                    };
                    // Every streamed chunk is handed out and the finish begins:
                    // the thread goes up now, whether or not regeneration has
                    // armed, and takes each chunk's fate as phase A decides it.
                    // Its thread waits for the fates
                    // ([`stark::multilinear_block::BlockRegen::await_rank`]),
                    // which the arm and the streamed groups' commits decide
                    // while the finish still runs; until the finish's end its
                    // window holds only its frontier.
                    start_early();
                    let emitted = builder.finish_streamed_keeping(&last, rest_gate, keep, bitwise_slot, terminal, |mut header| {
                        if let Some(range) = range {
                            header.public_output_bytes = range.output();
                        }
                        let (tx, rx) = std::sync::mpsc::channel();
                        // The rows the finish states, for the early statement.
                        let (rows_tx, rows_rx) = match early_on {
                            true => {
                                let (t, r) = std::sync::mpsc::channel();
                                (Some(t), Some(r))
                            }
                            false => (None, None),
                        };
                        btx.send(Built::Stream(Box::new(RestStream {
                            header,
                            tables: rx,
                            rows: rows_rx,
                        })))
                        .map_err(|_| Error::Prover("the layout thread stopped".into()))?;
                        let rows: Option<crate::tables::trace_builder::RowsSink<'_>> =
                            rows_tx.map(|t| {
                                Box::new(move |note: crate::tables::trace_builder::RowsNote| {
                                    let _ = t.send(note);
                                }) as crate::tables::trace_builder::RowsSink<'_>
                            });
                        let send: crate::tables::trace_builder::RestSink<'_> = Box::new(
                            move |emitted: crate::tables::trace_builder::Emitted| {
                                if let (Some(ledger), Some(table)) = (ledger, &emitted.table) {
                                    ledger.rest.fetch_add(memlog::rows_bytes(table), Relaxed);
                                }
                                tx.send(emitted).map_err(|_| {
                                    Error::Prover(
                                        "the layout thread stopped taking the rest".into(),
                                    )
                                })
                            },
                        );
                        Ok((send, rows))
                    });
                    if let Some(ledger) = ledger {
                        crate::tables::trace_builder::build_stamps::set_hook(None);
                        ledger.builder.store(0, Relaxed);
                        ledger.walk.store(0, Relaxed);
                        ledger.image.store(0, Relaxed);
                    }
                    let rest_regen = emitted?;
                    // The finish's end: the regenerator's window may now take
                    // the host's room.
                    early_paced.store(true, std::sync::atomic::Ordering::Release);
                    if deviations.abort_after_finish {
                        return Err(Error::Prover(
                            "a test's abort right after the finish".into(),
                        ));
                    }
                    let g = |b: usize| b as f64 / (1u64 << 30) as f64;
                    let (waited, waits) = rest_gate.waited();
                    eprintln!(
                        "BLOCK REST STREAM: the rest built as the gate admits each table under a \
                         {:.2} GiB gate, held at most {:.2} GiB (built and not yet placed) · {waits} \
                         acquisitions waited {waited:.2}s for room (summed) · building at most {} at \
                         once, {:.2} GiB the most",
                        g(rest_gate.budget()),
                        g(rest_gate.most()),
                        if rest_gate.build() == rest_gate.budget() {
                            "the gate".to_string()
                        } else {
                            format!("{:.2} GiB", g(rest_gate.build()))
                        },
                        g(rest_gate.building_most()),
                    );
                    if let Some(line) = crate::tables::trace_builder::take_row_scan_line() {
                        eprintln!("{line}");
                    }
                    if let Some(line) = crate::tables::trace_builder::take_bitwise_line() {
                        eprintln!("{line}");
                    }
                    let finish_marks = crate::tables::trace_builder::build_stamps::take();
                    let finished = start.elapsed().as_secs_f64();
                    if let Some(ledger) = ledger {
                        ledger.line("finish done");
                        ledger.logs.fetch_sub(memlog::logs_bytes(&last), Relaxed);
                    }
                    return Ok((
                        windows_done,
                        finished,
                        streamed,
                        window_stamps,
                        finish_marks,
                        rest_regen,
                    ));
                }
                let built_rest = match range {
                    Some(_) => builder.finish_range_with_bitwise(&last, bitwise_slot, terminal),
                    None => builder.finish_with_bitwise(&last, bitwise_slot),
                };
                if let Some(ledger) = ledger {
                    crate::tables::trace_builder::build_stamps::set_hook(None);
                    ledger.builder.store(0, Relaxed);
                    ledger.walk.store(0, Relaxed);
                    ledger.image.store(0, Relaxed);
                }
                let mut rest = built_rest?;
                if let Some(range) = range {
                    rest.public_output_bytes = range.output();
                }
                let finish_marks = crate::tables::trace_builder::build_stamps::take();
                // The builder's own rule.
                let padding = CutPadding::LastTable;
                split_keccak_rnd(&mut rest, options.keccak_rnd_rows_log2, padding, format.keccak_rnd)?;
                // Cut at the finish already, and held packed: a packed table
                // has no rows for `split_rows` to copy.
                if !options.finish_cuts {
                    split_ecdas(&mut rest, options.ecdas_rows_log2, padding, format.ecdas);
                    split_keccak(&mut rest, options.keccak_rows_log2, padding);
                    split_copy(&mut rest, options.copy_rows_log2, padding);
                }
                if deviations.omit_first_keccak_rnd && !rest.keccak_rnds.is_empty() {
                    rest.keccak_rnds.remove(0);
                }
                let finished = start.elapsed().as_secs_f64();
                if let Some(ledger) = ledger {
                    ledger.rest.store(rest.main_bytes(), Relaxed);
                    ledger.line("finish done");
                }
                let _ = btx.send(Built::Rest(Box::new(rest)));
                if let Some(ledger) = ledger {
                    // The run's last window goes as this thread ends.
                    ledger.logs.fetch_sub(memlog::logs_bytes(&last), Relaxed);
                }
                Ok((
                    windows_done,
                    finished,
                    streamed,
                    window_stamps,
                    finish_marks,
                    None,
                ))
            }));

            // One closed group waits for phase A; the packer holds the next.
            let (gtx, grx) = std::sync::mpsc::sync_channel(1);
            let pack_labels = group_labels.clone();
            let layout = scope.spawn(move || -> Result<Laid, Error> {
                if let Some(ledger) = ledger {
                    ledger.thread("layout");
                }
                let packer =
                    Packer {
                        open: Vec::new(),
                        witness: Vec::new(),
                        open_shapes: Vec::new(),
                        open_keys: Vec::new(),
                        group_keys: Vec::new(),
                        out: gtx,
                        cap,
                        max_polys: format.group_polys,
                        max_groups: format.max_groups,
                        start,
                        closed_at: Vec::new(),
                        blocked: 0.0,
                        replicated,
                        range: range.map(|job| RangePack {
                            job,
                            globals: Vec::new(),
                            prepared: None,
                        }),
                        ledger,
                        open_bytes: 0,
                        own: own_groups.then(|| OwnGroups {
                            open: Vec::new(),
                            witness: Vec::new(),
                            shapes: Vec::new(),
                            keys: Vec::new(),
                            places: Vec::new(),
                            each: (pair_owner == Some(0)).then(Vec::new),
                            bytes: 0,
                            main_places: Vec::new(),
                            placed: 0,
                            recorder,
                        }),
                        close_ahead: close_ahead.clone(),
                        local: format.local_lookups().then(|| LocalPack {
                            air: stream_airs.local_bytes.as_ref(),
                            fault: deviations.local_bytes,
                            open: None,
                            own: None,
                            made: 0,
                            places: local_places.clone(),
                        }),
                        labels: (ROUTE2_SLOT_GROUPS && (range.is_none() || pair_owner.is_some()))
                            .then(|| PackLabels {
                                run_airs,
                                labeler: slot_plan::Labeler::default(),
                                owned: pair_owner.map(slot_plan::OwnedLabeler::new),
                                table: pack_labels,
                                fault: deviations.class_label_fault,
                                hold: deviations.hold_class,
                                held: Vec::new(),
                                item_class: None,
                            }),
                        slot: (ROUTE2_SLOT_GROUPS && (range.is_none() || pair_owner.is_some()))
                            .then(|| SlotBuf {
                                run_airs,
                                stream: {
                                    let stream =
                                        slot_plan::SlotStream::new(cap.get(), format.group_polys);
                                    // The prefix's short last K goes to the finish class table by
                                    // table ([`Packer::end_own`]): never as a finish group of its own.
                                    if pair_owner == Some(0) {
                                        stream.holding_keccak()
                                    } else {
                                        stream
                                    }
                                },
                                items: Vec::new(),
                                pending: Vec::new(),
                                last_close: 0.0,
                                classes: String::new(),
                                sent: 0,
                                // The retry starts where the up-front choice leaves the plan
                                // with no slot group sent ([`Packer::leave_slots`]).
                                decided: packing == SlotPacking::Ordinary
                                    || skip_group_cap_choice(deviations),
                                ordinary: packing == SlotPacking::Ordinary,
                            }),
                    };
                // Off the inline path, the prepared columns wait until the
                // groups are sent.
                let inline = options.layout_workers == 0;
                // [`cluster::range::EarlyCounts`]: a worker's counts go out
                // once its rest is laid out, its global tables with it.
                let rest_of = |rest: RestIn, sink| {
                    let laid = match rest {
                        RestIn::Whole(traces) => lay_out_rest(
                            traces,
                            program,
                            kept,
                            opts,
                            format,
                            run_airs,
                            start,
                            inline && build_prepared,
                            sink,
                            options.rest_layout_bytes,
                            ledger,
                            options.max_rows.cpu,
                            replicated,
                            bitwise_slot,
                            range.map(cluster::range::Job::actual_start),
                            range,
                        ),
                        RestIn::Stream(stream) => lay_out_rest_streamed(
                            stream,
                            program,
                            kept,
                            opts,
                            run_airs,
                            airs_beside.then_some(EarlyAirs {
                                airs: rest_keccak_airs,
                                misnamed,
                            }),
                            start,
                            sink,
                            ledger,
                            live_recorder,
                            format.keccak_rnd,
                            format.ecdas,
                            format.page_run_log2,
                            close_ahead.clone(),
                            early_rest_tx,
                            replicated,
                            bitwise_slot,
                            range.map(cluster::range::Job::actual_start),
                            range,
                        ),
                    }?;
                    if let Some(range) = range {
                        range.send_counts_at_finish()?;
                    }
                    Ok::<_, Error>(laid)
                };
                let (streamed, rest) = if inline {
                    let (streamed, traces) = stream_inline(brx, stream_airs, packer, recorder)?;
                    (streamed, rest_of(RestIn::Whole(traces), None)?)
                } else {
                    stream_pipelined(
                        brx,
                        stream_airs,
                        packer,
                        options.layout_workers,
                        options.layout_ahead,
                        Some(rest_gate),
                        recorder,
                        Some(waits),
                        early_streamed_tx,
                        rest_of,
                    )?
                };
                let t = Instant::now();
                let StreamLaid {
                    mut packer,
                    shapes: streamed_shapes,
                    chunks,
                    placed_at,
                    rest: rest_packed,
                    ahead_most,
                } = streamed;
                let RestLaid {
                    table_counts,
                    fused_memory,
                    word_memory,
                    call_tables,
                    runtime_page_ranges,
                    num_private_input_pages,
                    public_output,
                    airs,
                    page_configs,
                    refs,
                    prepared,
                    tables: mut rest_tables,
                    marks: rest_marks,
                    slowest,
                    busy: rest_busy,
                    packed_rest,
                    records_rest,
                    laid_at,
                } = rest;
                let names: std::collections::HashMap<String, usize> = refs
                    .iter()
                    .enumerate()
                    .map(|(i, air)| (air.name().to_string(), i))
                    .collect();
                let mut shapes: Vec<Option<(usize, usize)>> = vec![None; refs.len()];
                let mut streamed_air = Vec::with_capacity(streamed_shapes.len());
                for &(table, index, shape) in &streamed_shapes {
                    let at = *names.get(&stream_name(table, index)).ok_or_else(|| {
                        Error::Prover(format!("no AIR for {}", stream_name(table, index)))
                    })?;
                    shapes[at] = Some(shape);
                    streamed_air.push((table, index, at));
                }
                // The tables the windows did not stream, packed in AIR order
                // after every streamed chunk (or already, as they were laid
                // out).
                for &(i, shape) in &rest_packed {
                    if shapes[i].replace(shape).is_some() {
                        return Err(Error::Prover(format!("table {i} built twice")));
                    }
                }
                let mut prepared_run = None;
                if !rest_tables.is_empty() {
                    let page_tables = block_page_tables(&page_configs, format)?;
                    let dense = crate::genesis::dense_page_tables(&page_configs, &page_tables);
                    let pages = page_positions(airs)?;
                    let mut first = Vec::new();
                    let prepared = crate::tables::trace_builder::prepared_handout(
                        &mut first,
                        &pages,
                        &dense,
                        decode_table_index(&refs)?,
                        false,
                        false,
                    );
                    let prepared = &first[prepared];
                    rest_tables.sort_by_key(|&(i, ..)| {
                        first
                            .iter()
                            .position(|&p| p == i)
                            .unwrap_or(first.len() + i)
                    });
                    prepared_run = Some(PreparedRun {
                        first: prepared[0],
                        shapes: rest_tables
                            .iter()
                            .filter(|(i, ..)| prepared.contains(i))
                            .map(|&(_, shape, ..)| shape)
                            .collect(),
                    });
                }
                for (i, shape, table, counts) in rest_tables {
                    if shapes[i].replace(shape).is_some() {
                        return Err(Error::Prover(format!("table {i} built twice")));
                    }
                    if let Some(prepared) = prepared_run.take_if(|run| run.first == i) {
                        packer.reserve_prepared(prepared)?;
                    }
                    packer.place(Key::Air(i), shape, table, counts)?;
                }
                let (group_keys, closed_at, blocked) = packer.finish()?;
                let mut marks = vec![("streamed placed", placed_at)];
                marks.extend(rest_marks);
                marks.push(("groups closed", start.elapsed().as_secs_f64()));
                let prepared = match prepared {
                    Some(prepared) => prepared,
                    None if !build_prepared => Vec::new(),
                    None => {
                        let prepared = prepared_tables(airs, &page_configs, format)?;
                        marks.push(("prepared", start.elapsed().as_secs_f64()));
                        if let Some(ledger) = ledger {
                            ledger.prepared.store(prepared_bytes(&prepared), Relaxed);
                        }
                        prepared
                    }
                };
                let shapes: Vec<(usize, usize)> = shapes
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| s.ok_or_else(|| Error::Prover(format!("table {i} never built"))))
                    .collect::<Result<_, _>>()?;
                for (air, &(width, _)) in refs.iter().zip(&shapes) {
                    if air.trace_layout().0 != width {
                        return Err(Error::Prover(format!(
                            "{}: {width} columns, the AIR declares {}",
                            air.name(),
                            air.trace_layout().0
                        )));
                    }
                }
                // Each LOCAL_BYTES after every other table, `j`-th at `N + j`,
                // 2^16 rows.
                let locals = group_keys
                    .iter()
                    .flatten()
                    .filter(|key| matches!(key, Key::Local(_)))
                    .count();
                let base = shapes.len();
                let mut shapes = shapes;
                shapes.extend(std::iter::repeat_n(
                    (local_bytes::cols::NUM_COLUMNS, local_bytes::LOG_ROWS),
                    locals,
                ));
                let groups = group_keys
                    .into_iter()
                    .map(|keys| {
                        keys.into_iter()
                            .map(|key| match key {
                                Key::Local(j) => Ok((base + j) as u32),
                                Key::Air(i) => Ok(i as u32),
                                Key::Streamed(table, index) => names
                                    .get(&stream_name(table, index))
                                    .map(|&i| i as u32)
                                    .ok_or_else(|| {
                                        Error::Prover(format!(
                                            "no AIR for {}",
                                            stream_name(table, index)
                                        ))
                                    }),
                            })
                            .collect::<Result<Vec<u32>, Error>>()
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                let busy = chunks + rest_busy + t.elapsed().as_secs_f64();
                let group_of = |table: usize| {
                    groups
                        .iter()
                        .position(|g| g.contains(&(table as u32)))
                        .unwrap_or(usize::MAX)
                };
                let rest_tables = laid_at
                    .iter()
                    .map(|&(i, at)| (refs[i].name().to_string(), at, group_of(i)))
                    .collect();
                let table_names = if range.is_some() || (cfg!(test) && deviations.host_only) {
                    refs.iter()
                        .map(|air| air.name().to_string())
                        .chain((0..locals).map(|i| format!("LOCAL_BYTES[{i}]")))
                        .collect()
                } else {
                    Vec::new()
                };
                Ok(Laid {
                    table_names,
                    table_counts,
                    fused_memory,
                    word_memory,
                    call_tables,
                    runtime_page_ranges,
                    num_private_input_pages,
                    public_output,
                    shapes,
                    groups,
                    prepared,
                    busy,
                    layout: LayoutStamps {
                        workers: options.layout_workers,
                        marks,
                        closed_at,
                        closed_before_bitwise: close_ahead.as_ref().is_some_and(|ahead| {
                            ahead.closed.load(std::sync::atomic::Ordering::Relaxed)
                        }),
                        blocked,
                        chunks,
                        slowest,
                        ahead_most,
                        packed_rest,
                        records_rest,
                        rest_tables,
                        #[cfg(test)]
                        host_only_heights: Vec::new(),
                        gpack: (false, [0; 4]),
                    },
                    streamed_air,
                    split: None,
                })
            });

            // A memory log: a group leaves the channel as the committer takes
            // it.
            let local = || {
                format.local_lookups().then(|| {
                    multilinear_block::LocalPhaseA::new(
                        local_bytes::LOCAL_BUSES.to_vec(),
                        local_lane,
                        local_lane_retry,
                    )
                })
            };
            let take_witness = || {
                grx.iter().inspect(|group: &CommitAssignment<'_>| {
                    if let Some(ledger) = ledger {
                        let bytes = group.witness.iter().map(cluster::WitnessTable::bytes).sum();
                        ledger.sent.fetch_sub(bytes, Relaxed);
                    }
                })
            };
            let block = match pass {
                cluster::Pass::Range(range)
                    if range.commits_streamed()
                        && range
                            .worker
                            .is_none_or(|worker| worker.owner_card().is_some()) =>
                {
                    let mut groups = Vec::new();
                    let mut commit = || {
                        let jobs = take_witness().filter_map(|mut group| {
                            let job = group
                                .witness
                                .iter()
                                .any(cluster::WitnessTable::is_streamed)
                                .then(|| {
                                    range.check_cancelled()?;
                                    // By owner: the range's leaf and the
                                    // group's index in it.
                                    let index = match pair_owner {
                                        // Route 2 pair: the packer's class label.
                                        Some(_) => {
                                            group_labels.get(group.index).ok_or_else(|| {
                                                Error::Prover(
                                                    "route 2 pair: a group without its label"
                                                        .into(),
                                                )
                                            })?
                                        }
                                        None => range.streamed_label(group.index)?,
                                    };
                                    #[cfg(test)]
                                    let index = if range.worker.is_some()
                                        && cluster::tcp::fault_is("wrong-stream-base")
                                    {
                                        eprintln!(
                                            "CLUSTER TEST streamed group {index} committed at {}",
                                            index + 1
                                        );
                                        index + 1
                                    } else {
                                        index
                                    };
                                    Ok((
                                        index,
                                        CommitAssignment {
                                            index: group.index,
                                            tables: Vec::new(),
                                            witness: std::mem::take(&mut group.witness),
                                        },
                                    ))
                                });
                            groups.push(group);
                            job
                        });
                        cluster::range::commit_many(jobs, &commit_config, options, format)
                    };
                    let committed = if let Some(card) = range.worker.and_then(|w| w.owner_card()) {
                        multilinear::gpu::in_indexed_card(card, commit)
                    } else {
                        commit()
                    };
                    StreamPhaseA::Range(committed.map(|committed| {
                        range.clock.mark("streamed-commits-done");
                        #[cfg(test)]
                        let committed = if range.worker.is_some()
                            && cluster::tcp::fault_is("wrong-stream-base")
                        {
                            committed
                                .into_iter()
                                .map(|(index, group)| (index - 1, group))
                                .collect()
                        } else {
                            committed
                        };
                        (groups, committed)
                    }))
                }
                cluster::Pass::Range(range) => {
                    let mut groups = Vec::new();
                    let mut committed = Vec::new();
                    let mut last_streamed = None;
                    let mut error = Ok(());
                    for mut group in take_witness() {
                        if range.commits_streamed()
                            && error.is_ok()
                            && group.witness.iter().any(cluster::WitnessTable::is_streamed)
                        {
                            let index = range.check_cancelled().and_then(|()| match pair_owner {
                                Some(_) => group_labels.get(group.index).ok_or_else(|| {
                                    Error::Prover("route 2 pair: a group without its label".into())
                                }),
                                None => range.streamed_label(group.index),
                            });
                            error = index.and_then(|index| {
                                let payload = CommitAssignment {
                                    index: group.index,
                                    tables: Vec::new(),
                                    witness: std::mem::take(&mut group.witness),
                                };
                                let commit = || {
                                    #[cfg(test)]
                                    let index = if range.worker.is_some()
                                        && cluster::tcp::fault_is("wrong-stream-base")
                                    {
                                        eprintln!(
                                            "CLUSTER TEST streamed group {index} committed at {}",
                                            index + 1
                                        );
                                        index + 1
                                    } else {
                                        index
                                    };
                                    cluster::range::commit(
                                        payload,
                                        index,
                                        &commit_config,
                                        options,
                                        format,
                                    )
                                };
                                let committed_group = if let Some(worker) = range.worker {
                                    multilinear::gpu::on_indexed_card(
                                        worker.range_card(group.index),
                                        false,
                                        commit,
                                    )
                                } else {
                                    commit()
                                }?;
                                last_streamed = range.clock.sample();
                                committed.push((index, committed_group));
                                Ok(())
                            });
                        }
                        groups.push(group);
                    }
                    if range.commits_streamed() && error.is_ok() {
                        // The last streamed group is known only after draining
                        // the packer. Keep the stamp from the commit itself.
                        if let Some(stamp) = last_streamed {
                            range.clock.mark_at("streamed-commits-done", stamp);
                        } else {
                            range.clock.mark("streamed-commits-done");
                        }
                    }
                    StreamPhaseA::Range(error.map(|()| (groups, committed)))
                }
                cluster::Pass::Coordinator { workers, .. } => StreamPhaseA::Plan(
                    cluster::Plan::collect(take_witness(), workers.count(), format.prepared, true),
                ),
                #[cfg(test)]
                cluster::Pass::Measure { parallel } => StreamPhaseA::Plan(cluster::Plan::collect(
                    take_witness(),
                    1,
                    format.prepared,
                    parallel,
                )),
                cluster::Pass::Worker { id, plan } => {
                    StreamPhaseA::Owned(plan.read(
                        id,
                        take_witness(),
                        |group| {
                            let index = group.index;
                            let local = local();
                            let commit_config = &commit_config;
                            let tables = group
                                .witness
                                .into_iter()
                                .map(cluster::WitnessTable::materialize)
                                .collect::<Result<_, _>>()?;
                            let commit = move || {
                                BlockCommitted::commit_replica_group::<
                                    multilinear::whir_hash::WhirSponge,
                                >(
                                    index,
                                    tables,
                                    commit_config,
                                    options.drop_levels,
                                    options.narrow,
                                    local,
                                )
                            };
                            commit().map_err(|e| {
                                Error::Prover(format!("cluster replica {id} group {index}: {e:?}"))
                            })
                        },
                        #[cfg(test)]
                        deviations.replica_fault,
                    ))
                }
                cluster::Pass::Local if deviations.host_only => {
                    let mut groups = CommitAssignments::from(&grx);

                    // The trace alone: each closed group counted and dropped as
                    // it comes, nothing committed.
                    let mut drained = Drained {
                        groups: 0,
                        tables: 0,
                        cells: 0,
                        at: 0.0,
                    };
                    for group in &mut groups {
                        drained.groups += 1;
                        drained.tables += group.len();
                        drained.cells += group
                            .iter()
                            .map(|table| (table.num_committed_columns() as u64) << table.num_vars())
                            .sum::<u64>();
                    }
                    drained.at = start.elapsed().as_secs_f64();
                    StreamPhaseA::Drained(drained)
                }
                cluster::Pass::Local => {
                    let mut groups = CommitAssignments::from(&grx);
                    let block = BlockCommitted::commit_groups_labeled::<
                        multilinear::whir_hash::WhirSponge,
                    >(
                        (&mut groups).inspect(|group| {
                            if let Some(ledger) = ledger {
                                ledger.sent.fetch_sub(memlog::group_bytes(group), Relaxed);
                            }
                        }),
                        &commit_config,
                        options.drop_levels,
                        options.narrow,
                        options.upload_ahead,
                        ledger.map(|ledger| ledger.block.clone()),
                        spill.clone(),
                        // A measurement, off unless asked: the proof is the same.
                        cs_probe.clone(),
                        // Under local lookups: each group's digests and local
                        // challenges right after its commit, and the lane's local
                        // argues when it is on.
                        local(),
                        (ROUTE2_SLOT_GROUPS && range.is_none()).then(|| group_labels.clone()),
                    );
                    StreamPhaseA::Local(groups.finish(block))
                }
            };
            // Finish draining after a replica refusal so its channel cannot
            // mask the mismatch with a secondary layout/finish error.
            if matches!(
                block,
                StreamPhaseA::Owned(Err(_))
                    | StreamPhaseA::Plan(Err(_))
                    | StreamPhaseA::Range(Err(_))
            ) {
                for _ in take_witness() {}
            }
            drop(grx);
            let early = early.map(|h| {
                h.join().unwrap_or_else(|_| EarlyOutcome {
                    sent: Err("its thread panicked".into()),
                })
            });
            (block, builder.join(), layout.join(), executor.join(), early)
        });
        stamps.head = head_log::take_lines();
        for line in &stamps.head {
            eprintln!("{line}");
        }
        if arrivals {
            let (ops, at) = crate::tables::trace_builder::keccak_rnd_arrivals::take();
            eprintln!(
                "BLOCK KECCAK_RND ARRIVALS: tables of {} rows (24 an operation) · {ops} operations in the \
                 windows · {} table(s) complete during the windows, at [{}] s since the prove began",
                1usize << options.keccak_rnd_rows_log2,
                at.len(),
                at.iter()
                    .map(|t| format!("{:.2}", t.duration_since(start).as_secs_f64()))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        (stamps.execute, stamps.executor) =
            executed.map_err(|_| Error::Prover("the block's executor panicked".into()))??;
        // A thread's error names the cause; a commit that ran out of groups only
        // says that it did. A builder that stopped because the layout thread
        // stopped taking its tables, or because its packer stopped the finish's
        // byte gate as it went down with the layout, names the layout's error,
        // when it has one: which of the two the builder meets first is a race.
        let built = built.map_err(|_| Error::Prover("the block's builder panicked".into()))?;
        if let (Err(Error::Prover(message)), Ok(Err(cause))) = (&built, &laid)
            && (message.starts_with("the layout thread stopped")
                || message.starts_with("the finish's byte gate stopped"))
        {
            return Err(Error::Prover(format!("{message}: {cause}")));
        }
        let (windows_done, finished, streamed, window_stamps, finish_marks, rest_regen) = built?;
        stamps.windows = window_stamps;
        stamps.build_marks = finish_marks;
        stamps.producer = waits.stamps();
        let mut laid =
            laid.map_err(|_| Error::Prover("the block's layout thread panicked".into()))??;
        if stream_keccak_rnd {
            // Where the streamed KECCAK_RND tables went: each group's count.
            let mut groups: Vec<(usize, usize)> = Vec::new();
            for &(table, _, air) in &laid.streamed_air {
                if table != StreamTable::KeccakRnd {
                    continue;
                }
                let g = laid
                    .groups
                    .iter()
                    .position(|g| g.contains(&(air as u32)))
                    .unwrap_or(usize::MAX);
                match groups.last_mut() {
                    Some((last, n)) if *last == g => *n += 1,
                    _ => groups.push((g, 1)),
                }
            }
            eprintln!(
                "BLOCK KECCAK_RND STREAMED: {} table(s) handed out during the windows of {} \
                 · records {} · group:tables [{}]",
                groups.iter().map(|&(_, n)| n).sum::<usize>(),
                laid.table_counts.keccak_rnd,
                if card_fill.keccak_rnd && options.pack_finished {
                    "on (the card fills them)"
                } else {
                    "off (laid out on the host)"
                },
                groups
                    .iter()
                    .map(|(g, n)| format!("{g}:{n}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        let calls = || {
            let heights: Vec<_> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
            block_statement_calls(
                laid.statement(&heights),
                &tag,
                elf_bytes,
                &format.chain_config(&laid.shapes),
            )
            .map_err(Error::Prover)
        };
        let mut owners = None;
        let inproc = match pass {
            cluster::Pass::Coordinator { workers, .. } => Some(workers),
            _ => None,
        };
        let mut block = match block {
            StreamPhaseA::Range(result) => {
                let (groups, committed) = result?;
                let range = range.expect("range build");
                eprintln!(
                    "BLOCK CLUSTER RANGE {}: cycles {}..{} · execute {:.6}s · walk {:.6} thread-s · build {:.6}s",
                    range.id,
                    range.actual_start(),
                    range.actual_end(),
                    stamps.executor.run,
                    stamps.windows.walk,
                    start.elapsed().as_secs_f64(),
                );
                // Where the range's build goes after its execution: the
                // walkers' catch-up, then the finish (the tables built from
                // the run's end state).
                let p = &stamps.producer;
                eprintln!(
                    "BLOCK CLUSTER RANGE {} SPLIT: windows collected at {:.3}s · run built at {:.3}s · finish {:.3}s · executor send-blocked {:.2}s · walker recv-wait {:.2}s · accumulator recv-wait {:.2}s · workers permit-wait {:.2}s recv-wait {:.2}s (summed)",
                    range.id,
                    windows_done,
                    finished,
                    finished - windows_done,
                    p.executor_send,
                    p.walker_recv,
                    p.accumulator_recv,
                    p.worker_permit,
                    p.worker_recv,
                );
                // The finish by part, as the one-card readout's BUILD MARKS.
                if !stamps.build_marks.is_empty() {
                    let marks: Vec<String> = stamps
                        .build_marks
                        .iter()
                        .map(|(label, at)| format!("{label} {at:.3}"))
                        .collect();
                    eprintln!(
                        "BLOCK CLUSTER RANGE {} MARKS (since the windows' end): {}",
                        range.id,
                        marks.join(" · ")
                    );
                }
                return Ok(cluster::Run::Range(cluster::range::Built {
                    laid,
                    groups,
                    committed,
                    // Route 2 pair: each group's class label, as the packer set it.
                    pair_labels: pair_owner.map(|_| group_labels.all()),
                }));
            }
            StreamPhaseA::Local(block) => block.map_err(|e| Error::Prover(format!("{e:?}")))?,
            StreamPhaseA::Owned(owned) => {
                let cluster::Pass::Worker { id, plan } = pass else {
                    unreachable!()
                };
                let owned = owned?;
                let worker_statement = calls()?;
                if worker_statement != plan.statement {
                    return Err(Error::Prover(format!(
                        "cluster replica {id} disagrees on the block statement"
                    )));
                }
                let exe_cpu = stamps.executor.usage.map_or(0.0, |u| u.user + u.system);
                let walked_at = bitwise_slot
                    .and_then(crate::tables::trace_builder::BitwiseSlot::walk_end)
                    .ok_or_else(|| {
                        Error::Prover(format!("cluster replica {id} did not finish its walk"))
                    })?
                    .duration_since(start)
                    .as_secs_f64();
                eprintln!(
                    "BLOCK CLUSTER REPLICA {id}: {} windows · execute {:.6}s own / {:.6} CPU-s · walk {:.6} summed thread-s · execute+walk wall {walked_at:.6}s · finish at {finished:.6}s · owned {} groups",
                    stamps.executor.windows,
                    stamps.executor.run,
                    exe_cpu,
                    stamps.windows.walk,
                    owned.len(),
                );
                return Ok(cluster::Run::Worker(owned));
            }
            StreamPhaseA::Plan(plan) => {
                let mut plan = plan?;
                plan.statement = calls()?;
                #[cfg(test)]
                if let cluster::Pass::Measure { parallel } = pass {
                    eprintln!(
                        "BLOCK CLUSTER PARITY: phase A witness {:.6}s parallel={parallel}",
                        start.elapsed().as_secs_f64()
                    );
                    return Err(Error::Prover("cluster parity measurement complete".into()));
                }
                let cluster::Pass::Coordinator { workers, airs } = pass else {
                    unreachable!()
                };
                eprintln!(
                    "BLOCK CLUSTER HANDOUT: {} groups · {} spanning windows · {} terminal · owners {:?}",
                    plan.owners.len(),
                    plan.spanning_groups,
                    plan.terminal_groups,
                    plan.owners,
                );
                let mut parts: Vec<_> = (0..plan.owners.len()).map(|_| None).collect();
                for (id, airs) in airs.iter().enumerate() {
                    let program =
                        Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
                    let mut worker_stamps = BlockStamps::default();
                    let cluster::Run::Worker(owned) = prove_streamed_on_host(
                        &program,
                        elf_bytes,
                        private_inputs,
                        window,
                        opts,
                        format,
                        options,
                        deviations,
                        packing,
                        cluster::Pass::Worker { id, plan: &plan },
                        airs,
                        &|_, _| {},
                        None,
                        &|_| {},
                        &mut worker_stamps,
                    )?
                    else {
                        unreachable!("a replica returns owned groups")
                    };
                    for (index, committed) in owned {
                        let (Some(&owner), Some(group), Some(slot)) = (
                            plan.owners.get(index),
                            laid.groups.get(index),
                            parts.get_mut(index),
                        ) else {
                            return Err(Error::Prover(format!("invalid replica group {index}")));
                        };
                        let shapes: Option<Vec<_>> = group
                            .iter()
                            .map(|&table| laid.shapes.get(table as usize).copied())
                            .collect();
                        if owner != id
                            || !shapes.is_some_and(|shapes| {
                                committed.is_replica_group(&shapes, &commit_config)
                            })
                        {
                            return Err(Error::Prover(format!(
                                "replica {id} returned inconsistent group {index}"
                            )));
                        }
                        if slot.replace(committed).is_some() {
                            return Err(Error::Prover(format!(
                                "duplicate replica commitment for group {index}"
                            )));
                        }
                    }
                }
                debug_assert_eq!(workers.count(), airs.len());
                owners = Some(plan.owners);
                BlockCommitted::assemble_replica_groups(parts)
                    .map_err(|e| Error::Prover(format!("{e:?}")))?
            }
            StreamPhaseA::Drained(drained) => {
                stamps.build = finished;
                stamps.streamed = (windows_done, streamed);
                stamps.prep = laid.busy;
                stamps.layout = laid.layout.clone();
                #[cfg(test)]
                {
                    stamps.layout.host_only_heights = laid
                        .table_names
                        .into_iter()
                        .zip(laid.shapes.iter().map(|&(_, log_rows)| 1 << log_rows))
                        .collect();
                }
                stamps.phase_a = start.elapsed().as_secs_f64();
                return Err(Error::Prover(format!(
                    "{HOST_ONLY}: the trace built and drained at {:.2}s · {} groups · {} tables · {} \
                     cells · nothing committed",
                    drained.at, drained.groups, drained.tables, drained.cells
                )));
            }
        };
        if deviations.narrow_width_map && !narrow_width_fault(&mut block) {
            return Err(Error::Prover("no narrow table to break".into()));
        }
        stamps.build = finished;
        stamps.streamed = (windows_done, streamed);
        stamps.prep = laid.busy;
        stamps.layout = laid.layout.clone();
        stamps.layout.gpack = (options.gpack, gpack::counts_since(gpack_start));
        stamps.phase_a = start.elapsed().as_secs_f64();
        stamps.pinned = multilinear::pinned::stats();
        if let Some(ledger) = ledger {
            ledger.line("phase A end");
        }
        // Phase A's freed pages back to the OS before phase B allocates: when
        // the block's memory is short (`note_pressure_past`, read once more
        // here), or as `LAMBDA_VM_ALLOC_PURGE` names it.
        note_pressure_past(HostReading::now().real_bytes(), target);
        crate::alloc_purge::purge_point("phase-a");
        // The shadow regenerator starts here, beside the rest of the prove; it
        // drops nothing, and any exit of the prove stops and joins it.
        let shadow_recipes = regen_recorder
            .as_ref()
            .filter(|r| r.digests())
            .map(|r| r.recipes());
        let shadow = shadow_recipes.as_ref().map(|(recipes, _)| {
            regen::ShadowRun::spawn(
                elf_bytes.to_vec(),
                private_inputs.to_vec(),
                options.max_rows.clone(),
                window,
                recipes.clone(),
                stream_form,
                deviations.regen_drop_one_op,
            )
        });
        // Live regeneration: what phase A dropped, rebuilt beside phase B in
        // rank order. A dropped table is the chunk its rank names (the chunks
        // are placed first, in hand-out order), or the prove stops here.
        // The streamed chunks' regenerator started at the finish's end, when it
        // did (N4c).
        let requested = planned_drops.load(std::sync::atomic::Ordering::Relaxed);
        if requested > 0 {
            let dropped = block.regen().map_or(0, |regen| regen.report().bytes);
            if dropped < requested {
                let g = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
                return Err(Error::Prover(format!(
                    "block memory target {:.2} GiB is below the estimated floor {:.2} GiB after all available drops",
                    g(target),
                    g(target.saturating_add(requested - dropped)),
                )));
            }
            // The drop worker has finished. Return free pageable extents before
            // opening groups beside the generators.
            crate::alloc_purge::purge_now();
        }
        let early = early_owned.lock().unwrap_or_else(|e| e.into_inner()).take();
        let early_spawned = early.as_ref().map(regen::EarlyStart::started);
        let (early_runs, early_pacer) = match early.map(regen::EarlyStart::join) {
            Some((runs, pacer)) => (Some(runs), pacer),
            None => (None, None),
        };
        // Its head start is its regenerator's, started once the fates were
        // known; a thread that started none (nothing dropped) gave none.
        let early_started = early_runs.as_ref().and_then(|e| e.live_started);
        let early_streamed_waited = early_runs.as_ref().map(|e| e.streamed_waited);
        let mut rest_regen = rest_regen;
        let live = match (block.regen().cloned(), &regen_recorder) {
            (Some(live_regen), Some(recorder)) => {
                let drops = live_regen.report();
                let windows = live_regen.windows().to_vec();
                let window_of = std::sync::Arc::clone(&windows[0]);
                let mut plans = live_regen.into_plan().into_iter();
                let streamed_plan = plans.next();
                let rest_plan = plans.next();
                // The rest's dropped tables (N3), built again from the lists the
                // finish kept; with none dropped, the lists go now.
                let rest_run = match rest_plan {
                    Some(plan) if !plan.dropped.is_empty() => {
                        let regen = rest_regen.take().ok_or_else(|| {
                            Error::Prover(
                                "rest tables were dropped but the finish kept no lists".into(),
                            )
                        })?;
                        let producer = plan.producer.ok_or_else(|| {
                            Error::Prover("the rest's window has no producer".into())
                        })?;
                        Some(regen::RestRun::spawn(
                            regen,
                            recorder.rest_blocks(),
                            std::sync::Arc::clone(&plan.window),
                            producer,
                            plan.dropped,
                            regen::rest_generators(),
                            deviations.rest_faults,
                        ))
                    }
                    _ => None,
                };
                drop(rest_regen.take());
                let run = match early_runs {
                    Some(early) => {
                        if let Some(why) = early.error {
                            return Err(Error::Prover(format!("early regeneration: {why}")));
                        }
                        // It rebuilds the streamed chunks phase A dropped, each
                        // the chunk its rank names.
                        let planned: Vec<u64> =
                            streamed_plan.as_ref().map_or_else(Vec::new, |plan| {
                                plan.dropped.iter().map(|(r, _)| *r).collect()
                            });
                        let started: Vec<u64> = early.keys.iter().map(|(r, _)| *r).collect();
                        if planned != started {
                            return Err(Error::Prover(format!(
                                "the early regenerator took {} streamed chunks, phase A dropped {}",
                                started.len(),
                                planned.len()
                            )));
                        }
                        for (rank, key) in &early.keys {
                            if !laid
                                .streamed_air
                                .get(*rank as usize)
                                .is_some_and(|&(t, i, _)| (t, i) == *key)
                            {
                                return Err(Error::Prover(format!(
                                    "dropped table {rank} is not the chunk its rank names"
                                )));
                            }
                        }
                        early.live
                    }
                    None => match streamed_plan
                        .filter(|plan| !plan.dropped.is_empty())
                        .and_then(|plan| plan.producer.map(|producer| (plan.dropped, producer)))
                    {
                        Some((dropped, producer)) => {
                            let mut keyed = Vec::with_capacity(dropped.len());
                            for (rank, slot) in dropped {
                                let key = recorder
                                    .chunk_at(rank as usize)
                                    .filter(|key| {
                                        laid.streamed_air
                                            .get(rank as usize)
                                            .is_some_and(|&(t, i, _)| (t, i) == *key)
                                    })
                                    .ok_or_else(|| {
                                        Error::Prover(format!(
                                            "dropped table {rank} is not the chunk its rank names"
                                        ))
                                    })?;
                                keyed.push((key, slot));
                            }
                            Some(regen::LiveRun::spawn(
                                elf_bytes.to_vec(),
                                private_inputs.to_vec(),
                                options.max_rows.clone(),
                                window,
                                std::sync::Arc::clone(&window_of),
                                producer,
                                keyed,
                                stream_form,
                                deviations.regen_faults,
                                regen_ahead,
                                None,
                            ))
                        }
                        None => None,
                    },
                };
                Some((drops, window_of, run, windows.get(1).cloned(), rest_run))
            }
            _ => None,
        };
        drop(rest_regen);
        // Each group's rebuilt class, which phase B's order follows (below);
        // all `None`, and the group order, when nothing was dropped.
        let classes = block.rebuilt_classes().map_err(|g| {
            Error::Prover(format!(
                "group {g} dropped tables of two classes for phase B to rebuild"
            ))
        })?;
        stamps.tables = laid.shapes.len();
        stamps.cells = laid.shapes.iter().map(|&(w, n)| w << n).sum();

        let config = format.chain_config(&laid.shapes);
        if config.log_blowup != commit_config.log_blowup
            || config.log_folding != commit_config.log_folding
            || config.format != commit_config.format
        {
            return Err(Error::Prover(
                "phase A committed under a config the block's shapes do not give".into(),
            ));
        }
        let table_num_vars: Vec<u8> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
        // Route 2's canonical order (D-ROUTE2-ORDER (d)): the groups stated,
        // absorbed and carried sorted by class (K, C, W, E, F, P), each class in
        // its close order; phase B's state and order stay in commit indices.
        // The labels are recomputed here from the laid groups and must be the
        // ones the packer committed under.
        let packed_labels = group_labels.all();
        let mut local_base = 0usize;
        let canon: Option<Vec<usize>> = if packed_labels.is_empty() {
            None
        } else {
            let refs = run_airs
                .get()
                .ok_or_else(|| Error::Prover("the run's AIR set was never built".into()))?
                .air_refs();
            let tables: Vec<Vec<(String, usize, usize)>> = laid
                .groups
                .iter()
                .map(|group| {
                    group
                        .iter()
                        .map(|&i| {
                            let i = i as usize;
                            let kind = refs.get(i).map_or("LOCAL_BYTES".to_string(), |air| {
                                slot_plan::kind_of(air.name())
                            });
                            (kind, laid.shapes[i].0, laid.shapes[i].1)
                        })
                        .collect()
                })
                .collect();
            let labels = slot_plan::labels_of_groups(&tables, commit_config.format.stack)
                .map_err(Error::Prover)?;
            let differ = packed_labels.len() != labels.len()
                || labels
                    .iter()
                    .zip(&packed_labels)
                    .any(|(l, p)| Some(*l) != *p);
            // A test's lying prover ([`Deviations::class_label_fault`]) goes on
            // under the labels it committed under, for the verifier to refuse.
            let labels = match (differ, deviations.class_label_fault) {
                (false, _) => labels,
                (true, true) => packed_labels.iter().map(|l| l.unwrap_or(0)).collect(),
                (true, false) => {
                    return Err(Error::Prover(format!(
                        "route 2: the packer's labels {packed_labels:x?} are not the groups' \
                         {labels:x?}"
                    )));
                }
            };
            let canon = slot_plan::canonical_order(&labels);
            eprintln!("ROUTE2 CANONICAL ORDER: commit -> place {canon:?} · labels {labels:x?}");
            local_base = refs.len();
            Some(canon)
        };
        let stated_groups: Vec<Vec<u32>> = match &canon {
            None => laid.groups.clone(),
            Some(canon) => slot_plan::stated_groups(&laid.groups, canon, local_base),
        };
        let mut transcript = multilinear::whir_hash::whir_sponge();
        let prepared_columns = std::mem::take(&mut laid.prepared);
        let statement = laid.statement_of(&table_num_vars, &stated_groups);
        let replay =
            block_phase_b_statement(inproc, &mut transcript, statement, &tag, elf_bytes, &config)?;
        let (prepared, tampered, derive) =
            prover_prepared(prepared_columns, &laid.groups, &config, deviations)?;
        stamps.prepared = (prepared.len(), derive);
        if let Some(ledger) = ledger {
            ledger.line("prepared committed");
        }
        let mut final_roots = prepared_roots(&prepared);
        if let Some(canon) = &canon {
            for (group, _) in &mut final_roots {
                *group = canon[*group];
            }
            final_roots.sort_by_key(|(group, _)| *group);
        }
        if let Some(outcome) = early_outcome {
            let misses = crate::tables::trace_builder::rows_misses();
            match outcome.sent {
                Ok((early, roots, at)) => {
                    let ended = start.elapsed().as_secs_f64();
                    let verdict = match early_differs(early.view(), &roots, statement, &final_roots)
                    {
                        None => "statement and roots match".to_string(),
                        Some(why) => {
                            EARLY_MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            format!("MISMATCH ({why})")
                        }
                    };
                    eprintln!(
                        "BLOCK EARLY STATEMENT: sent at {at:.3}s · phase A ended at {ended:.3}s · lead \
                         {:.3}s · {verdict} · rows misses {misses}",
                        ended - at
                    );
                }
                Err(why) => {
                    eprintln!("BLOCK EARLY STATEMENT: not sent ({why}) · rows misses {misses}")
                }
            }
        }
        on_statement(statement, &final_roots);
        let borrowed: Vec<Vec<&Mle<F>>> = prepared
            .iter()
            .map(|p| multilinear::stacking::borrow(&p.columns))
            .collect();
        let openings: Vec<multilinear_block::BlockPrepared<'_, F>> = prepared
            .iter()
            .zip(&borrowed)
            .map(|(p, columns)| multilinear_block::BlockPrepared {
                joint_prefix: false,
                card: 0,
                group: p.group,
                tables: p.tables.clone(),
                commitment: (&p.commitment).into(),
                columns,
                packed: None,
            })
            .collect();
        let _ = multilinear::whir_split::take_chain();
        let top_secs_before = multilinear::whir_commit::top_path_secs();
        let t = Instant::now();
        let paths_before = multilinear::whir_commit::top_path_counts();
        let routes_before = multilinear::whir_commit::top_path_routes();
        let widens_before = multilinear::narrow::host_widens();
        let identity = |g: usize| g;
        let canonical = |g: usize| canon.as_ref().map_or(g, |canon| canon[g]);
        let fork_of: &dyn Fn(usize) -> usize = match (&deviations.fork_of, &canon) {
            (Some(f), _) => f,
            (None, Some(_)) => &canonical,
            (None, None) => &identity,
        };
        // Phase B's order (N3): the groups with nothing dropped first, then the
        // rebuilt streamed and rest groups interleaved by their cells, so each
        // regenerator keeps up with only its share of phase B's pace.
        let group_cells = group_cells(&laid.shapes, &laid.groups);
        let order: Vec<usize> = match deviations.phase_b_order {
            Some(order) => order(laid.groups.len()),
            None => led_order(&classes, &group_cells, regen_lead),
        };
        // The group of the most tables first, under the knob, where phase B
        // rebuilds nothing (each rebuilt class goes in group order) and no
        // test's order is set; a measurement's list below still wins.
        let many_first = phase_b_many_first(deviations.phase_b_many_first)?;
        let order = match group_of_most_tables(&laid.groups) {
            Some(g)
                if many_first
                    && deviations.phase_b_order.is_none()
                    && classes.iter().all(Option::is_none) =>
            {
                eprintln!(
                    "BLOCK PHASE-B MANY FIRST: on ({PHASE_B_MANY_FIRST_ENV}) · group {g} of {} ({} tables) \
                     first",
                    laid.groups.len(),
                    laid.groups[g].len()
                );
                put_first(&[g], order).map_err(Error::Prover)?
            }
            _ => {
                eprintln!(
                    "BLOCK PHASE-B MANY FIRST: {} ({PHASE_B_MANY_FIRST_ENV})",
                    if !many_first {
                        "off (the default)"
                    } else if deviations.phase_b_order.is_some() {
                        "on, but a test's order is set: not applied"
                    } else {
                        "on, but phase B rebuilds groups: not applied"
                    }
                );
                order
            }
        };
        // `W3_PROBE_FIRST_GROUPS`, a measurement's: these groups first.
        let probe_first = probe_first_groups()?;
        let order = match probe_first {
            None => order,
            Some(_) if classes.iter().any(Option::is_some) => {
                return Err(Error::Prover(
                    "W3_PROBE_FIRST_GROUPS: a group is rebuilt in phase B, whose classes go in \
                     group order"
                        .into(),
                ));
            }
            Some(first) => put_first(&first, order).map_err(Error::Prover)?,
        };
        // Each class's regenerator deposits in its rank order, its groups'
        // order: an order that takes a class's groups otherwise could wait on a
        // deposit its window does not admit yet, so it is refused rather than
        // run.
        for class in 0..2usize {
            let taken: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&g| classes.get(g).copied().flatten() == Some(class))
                .collect();
            if taken.windows(2).any(|w| w[0] > w[1]) {
                return Err(Error::Prover(
                    "phase B must take each class's rebuilt groups in group order".into(),
                ));
            }
        }
        // Phase B starts: an early start's windows go to their phase-B sizes.
        early_gate.store(true, std::sync::atomic::Ordering::Release);
        // The card-rows counters as phase B starts (the block's end line holds
        // both phases); none under `LAMBDA_VM_CARD_ROWS=off`.
        if let Some(line) = multilinear::gpu::card_rows_report() {
            eprintln!(
                "BLOCK CARD ROWS AT PHASE B START: {}",
                line.trim_start_matches("BLOCK CARD ROWS: ")
            );
        }
        let phase_b_start = Instant::now();
        let phase_b_unix = stark::prove_split::epoch_secs();
        stamps.phase_b_order = order.clone();
        stamps.phase_b_overlap = options.phase_b_overlap != multilinear_block::PhaseBOverlap::Off;
        stamps.phase_b_pinned = options.phase_b_overlap == multilinear_block::PhaseBOverlap::Pinned;
        let phase_b_sched = phase_b_sched_from_env();
        stamps.phase_b_sched = phase_b_sched;
        let readbacks_before = multilinear::gpu::background_readbacks();
        // Under local lookups: the digests phase A absorbed, each from its
        // table's own layout, must be the AIRs' ([`local_digests`], the words
        // the verifier computes from its statements); a difference is the
        // prover's error here, not a proof the verifier refuses.
        if format.local_lookups() {
            let refs = run_airs
                .get()
                .ok_or_else(|| Error::Prover("the run's AIR set was never built".into()))?
                .air_refs();
            let local_air: AirRef<'_> = stream_airs.local_bytes.as_ref();
            let digests = local_digests::<multilinear::whir_hash::WhirSponge>(
                &laid.groups,
                &laid.shapes,
                |i| {
                    refs.get(i)
                        .copied()
                        .or_else(|| (i < laid.shapes.len()).then_some(local_air))
                },
            )?;
            if block.local_digests() != Some(&digests[..]) {
                return Err(Error::Prover(
                    "local lookups: the digests taken at commit time are not the AIRs'".into(),
                ));
            }
        }
        if let Some((workers, statement)) = replay {
            let refs = run_airs
                .get()
                .ok_or_else(|| Error::Prover("the run's AIR set was never built".into()))?
                .air_refs();
            let local_air: AirRef<'_> = stream_airs.local_bytes.as_ref();
            let fixed = cluster_preprocessed(&laid.groups, |i| {
                refs.get(i).copied().or_else(|| {
                    (format.local_lookups() && i < laid.shapes.len()).then_some(local_air)
                })
            })?;
            block.set_inproc_owners(workers, statement, fixed, owners);
        }
        let (proof, argues, prepared_openings, groups, commit_ood, local_argues) =
            multilinear_block::block_prove_in_order::<_, _, _>(
                match &canon {
                    Some(canon) => block.with_canonical_order(canon.clone()),
                    None => block,
                }
                .with_phase_b_overlap(phase_b_overlap(options))
                .with_overlap_faults(deviations.overlap_faults)
                .with_sched_stamps(phase_b_sched)
                // Under `LAMBDA_VM_TWO_CARD_SPLIT` the groups may split over
                // two cards; a group phase B rebuilds stays on card 0, so
                // each class keeps its order on one driver.
                .with_two_card_split(classes.iter().map(Option::is_some).collect()),
                &config,
                &mut transcript,
                &openings,
                &tampered,
                fork_of,
                &deviations.argue,
                on_group,
                &order,
                None,
            )
            .map_err(|e| Error::Prover(format!("{e:?}")))?;
        stamps.phase_b = t.elapsed().as_secs_f64();
        // The process's counts of the paths a card refusal (or a store read
        // from another card) takes, as the base's phase B ends: a two-card arm
        // must show the one-card arm's counts, and no cross-card decline.
        eprintln!(
            "BLOCK HOST PATHS: host fallbacks {} · openings staged from the host {} · host widens {} tables \
             · host fills {} tables · cross-card declines {}",
            multilinear::gpu::host_fallbacks(),
            multilinear::gpu::openings_staged_from_host(),
            multilinear::narrow::host_widens().0,
            multilinear::records::fills().1,
            multilinear::gpu::cross_card_declines(),
        );
        stamps.phase_b_unix = Some((phase_b_unix, stark::prove_split::epoch_secs()));
        let readbacks_after = multilinear::gpu::background_readbacks();
        stamps.background_readbacks = (
            readbacks_after.0 - readbacks_before.0,
            readbacks_after.1 - readbacks_before.1,
            readbacks_after.2,
        );
        if let Some((drops, window_of, run, rest_window, rest_run)) = live {
            let recipes = recorder.map_or(0, |r| r.recipes().0.len());
            let mut lines = vec![regen::dropped_line(regen_mode, &drops, recipes)];
            if let Some(purges) = &drop_purges {
                lines.push(regen::keep_line(&drops));
                lines.push(purges.line());
            }
            let rest_report = rest_run.map(regen::RestRun::join);
            let offset = run.as_ref().map(|run| {
                phase_b_start
                    .saturating_duration_since(run.started())
                    .as_secs_f64()
            });
            let report = run.map(regen::LiveRun::join);
            if let Some(report) = &report {
                lines.push(report.line());
                lines.extend(report.pacer.clone());
                for failure in report.failures.iter().take(20) {
                    lines.push(format!("BLOCK REGEN FAILED {failure}"));
                }
            }
            let head_start =
                early_started.map(|t| phase_b_start.saturating_duration_since(t).as_secs_f64());
            let early_pace = early_pacer.and_then(|pacer| pacer.join().ok());
            lines.push(regen::head_start_line(
                head_start,
                early_spawned.map(|t| phase_b_start.saturating_duration_since(t).as_secs_f64()),
                early_streamed_waited,
                early_pace,
            ));
            lines.push(format!("BLOCK REGEN window: {}", window_of.report()));
            if let Some(report) = &rest_report {
                lines.push(report.line());
                for failure in report.failures.iter().take(20) {
                    lines.push(format!("BLOCK REGEN REST FAILED {failure}"));
                }
            }
            if let (Some(window), Some((tables, bytes))) = (&rest_window, drops.by_class.get(1))
                && *tables > 0
            {
                lines.push(format!(
                    "BLOCK REGEN rest window: {} · {tables} tables {:.2} GiB dropped",
                    window.report(),
                    *bytes as f64 / (1u64 << 30) as f64
                ));
            }
            let in_class = |c: usize| classes.iter().filter(|&&k| k == Some(c)).count();
            lines.push(format!(
                "BLOCK REGEN phase B order: {} of {} groups rebuilt ({} streamed, {} rest), \
                 interleaved after the others · phase B began {} after the regenerator · {} \
                 streamed groups ahead of the rest's first",
                classes.iter().filter(|c| c.is_some()).count(),
                classes.len(),
                in_class(0),
                in_class(1),
                offset.map_or("n/a".to_string(), |s| format!("{s:.2} s")),
                order
                    .iter()
                    .filter(|&&g| classes.get(g).copied().flatten().is_some())
                    .take_while(|&&g| classes[g] == Some(0))
                    .count(),
            ));
            let spans: Vec<(f64, f64)> = groups.iter().map(|g| (g.start_b, g.end_b)).collect();
            // Measurement (route-2 gate A): each group's phase-B turn and its argue/encode/open seconds.
            lines.push(format!(
                "BLOCK PHASE-B GROUPS (g:start-end:argue/encode/open): {}",
                groups
                    .iter()
                    .enumerate()
                    .map(|(g, s)| format!(
                        "{g}:{:.3}-{:.3}:{:.3}/{:.3}/{:.3}",
                        s.start_b, s.end_b, s.argue, s.encode, s.open
                    ))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
            lines.push(regen::order_taken_line(
                &order,
                &classes,
                &group_cells,
                &spans,
            ));
            for line in &lines {
                eprintln!("{line}");
            }
            stamps.regen = Some(regen::RegenStamps {
                recipes,
                dropped: drops.tables,
                dropped_bytes: drops.bytes,
                armed_kept: drops.armed_kept.0,
                regenerated: report.as_ref().map_or(0, |r| r.deposited)
                    + rest_report.as_ref().map_or(0, |r| r.deposited),
                mismatches: report.as_ref().map_or(0, |r| r.mismatches)
                    + rest_report.as_ref().map_or(0, |r| r.mismatches),
                failed: report.as_ref().map_or(0, |r| r.failures.len() + r.skipped)
                    + rest_report.as_ref().map_or(0, |r| r.failures.len()),
                error: report
                    .as_ref()
                    .and_then(|r| r.error.clone())
                    .or_else(|| rest_report.as_ref().and_then(|r| r.error.clone())),
                rest_dropped: drops.by_class.get(1).map_or(0, |c| c.0),
                rest_regenerated: rest_report.as_ref().map_or(0, |r| r.deposited),
                held: drops.held,
                phase_b_order: order.clone(),
                head_start,
                lines,
                ..regen::RegenStamps::default()
            });
        }
        if let (Some(shadow), Some((recipes, stray))) = (shadow, &shadow_recipes) {
            let prove_offset = phase_b_start
                .saturating_duration_since(shadow.started())
                .as_secs_f64();
            let waited = Instant::now();
            let report = shadow.join();
            let joined = waited.elapsed().as_secs_f64();
            let group_of_air: std::collections::HashMap<u32, usize> = laid
                .groups
                .iter()
                .enumerate()
                .flat_map(|(g, tables)| tables.iter().map(move |&t| (t, g)))
                .collect();
            let air_of: std::collections::HashMap<(StreamTable, usize), usize> = laid
                .streamed_air
                .iter()
                .map(|&(table, index, air)| ((table, index), air))
                .collect();
            let streamed_cells: u64 = laid
                .streamed_air
                .iter()
                .map(|&(_, _, air)| {
                    let (w, n) = laid.shapes[air];
                    (w as u64) << n
                })
                .sum();
            let spans: Vec<(f64, f64)> = groups.iter().map(|g| (g.start_b, g.end_b)).collect();
            let readout = regen::shadow_readout(
                recipes,
                *stray,
                &report,
                &|table, index| {
                    air_of
                        .get(&(table, index))
                        .and_then(|&air| group_of_air.get(&(air as u32)).copied())
                },
                laid.streamed_air.len(),
                streamed_cells,
                &spans,
                stamps.phase_b,
                prove_offset,
                joined,
            );
            for line in &readout.lines {
                eprintln!("{line}");
            }
            stamps.regen = Some(readout);
        }
        if spill.is_some() {
            let g = |b: u64| b as f64 / (1u64 << 30) as f64;
            let host = match *host_most.lock().unwrap_or_else(|e| e.into_inner()) {
                Some(h) => format!(" · host at most {:.2} GiB", g(h.bytes())),
                None => String::new(),
            };
            // With the page-locked pool, what the host really held beside it
            // and what the real-memory guard alone decided (said only when the
            // pool hid some of the host).
            use std::sync::atomic::Ordering::Relaxed;
            let real_most = real_guard.most.load(Relaxed);
            stamps.real_guard_alone = real_guard.alone.load(Relaxed);
            let netted_most = host_most
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .map_or(0, |h| h.bytes());
            let host = if real_most > netted_most {
                format!(
                    "{host} · really {:.2} GiB, the page-locked pool counted · the real-memory guard alone decided {}",
                    g(real_most),
                    stamps.real_guard_alone
                )
            } else {
                host
            };
            stamps.drops = Some(format!(
                "live regeneration decides as `auto` (target {:.1} GiB){host}",
                g(target)
            ));
        }
        if multilinear::whir_split::enabled() {
            let chain = multilinear::whir_split::take_chain();
            let top_secs = multilinear::whir_commit::top_path_secs();
            let names = [
                "grind",
                "sumcheck",
                "fold",
                "commit_folded",
                "ood",
                "queries",
            ];
            stamps.open_split = names.into_iter().zip(chain.six).collect();
            stamps.open_split.push(("round_wall", chain.round_wall));
            let q = [
                "query_sample",
                "tree_rebuild",
                "coset_gather",
                "open_assemble",
            ];
            stamps.open_split.extend(q.into_iter().zip(chain.queries));
            stamps
                .open_split
                .push(("top_gather", top_secs.0 - top_secs_before.0));
            stamps
                .open_split
                .push(("top_rehash", top_secs.1 - top_secs_before.1));
            stamps.open_split.push(("chains", chain.chain_count as f64));
            stamps.open_split.push(("rounds", chain.round_count as f64));
        }
        let paths_after = multilinear::whir_commit::top_path_counts();
        stamps.top_paths = (
            paths_after.0 - paths_before.0,
            paths_after.1 - paths_before.1,
        );
        let routes_after = multilinear::whir_commit::top_path_routes();
        stamps.top_routes = (
            (
                routes_after.0.0 - routes_before.0.0,
                routes_after.0.1 - routes_before.0.1,
            ),
            (
                routes_after.1.0 - routes_before.1.0,
                routes_after.1.1 - routes_before.1.1,
            ),
        );
        stamps.drop_levels = Some(options.drop_levels);
        let widens_after = multilinear::narrow::host_widens();
        stamps.narrow = options.narrow;
        stamps.host_widens = (
            widens_after.0 - widens_before.0,
            widens_after.1 - widens_before.1,
        );
        let fills_after = multilinear::records::fills();
        stamps.records_fills = (
            fills_after.0 - fills_before.0,
            fills_after.1 - fills_before.1,
        );
        let ((widens, widen_s), (fills, fill_s)) = multilinear::records::upload_times();
        stamps.upload_times = (
            (widens - times_before.0.0, widen_s - times_before.0.1),
            (fills - times_before.1.0, fill_s - times_before.1.1),
        );
        stamps.groups = groups;
        if let Some(ledger) = ledger {
            ledger.line("proof done");
            ledger.report();
            stamps.mem_terms = ledger.terms();
        }
        Ok(cluster::Run::Proof(BlockWhirProof {
            proof,
            table_num_vars,
            runtime_page_ranges: laid.runtime_page_ranges,
            table_counts: laid.table_counts,
            public_output: laid.public_output,
            num_private_input_pages: laid.num_private_input_pages,
            groups: stated_groups,
            prepared: prepared_openings,
            argues,
            commit_ood,
            fused_memory: laid.fused_memory,
            word_memory: laid.word_memory,
            call_tables: laid.call_tables,
            local: local_argues,
            split: None,
        }))
    }
}

/// The bytes [`absorb_block`] appends, in its order and with its pad: what an
/// in-guest verifier absorbs as one run of program constants. One stream, so a
/// test can hold the two to the same transcript.
pub(crate) fn block_statement_bytes(
    statement: BlockStatement<'_>,
    tag: &[u8],
    elf_digest: &multilinear::whir_commit::Commitment,
    config: &multilinear::whir_chain::ChainConfig,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(tag);
    bytes.extend_from_slice(elf_digest);
    bytes.extend_from_slice(&(statement.public_output.len() as u64).to_le_bytes());
    bytes.extend_from_slice(statement.public_output);
    for count in statement::table_count_values(statement.table_counts) {
        bytes.extend_from_slice(&count.to_le_bytes());
    }
    for word in fused_statement_words(statement.word_memory, statement.call_tables) {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend_from_slice(&(statement.num_private_input_pages as u64).to_le_bytes());
    bytes.extend_from_slice(&(statement.runtime_page_ranges.len() as u64).to_le_bytes());
    for range in statement.runtime_page_ranges {
        bytes.extend_from_slice(&range.base.to_le_bytes());
        bytes.extend_from_slice(&range.count.to_le_bytes());
    }
    bytes.extend_from_slice(&(statement.table_num_vars.len() as u64).to_le_bytes());
    bytes.extend_from_slice(statement.table_num_vars);
    for value in [
        config.log_blowup as u64,
        config.fold_word(),
        config.num_queries as u64,
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&[config.grind.folding, config.grind.ood, config.grind.query]);
    bytes.resize(bytes.len() + statement::statement_padding(bytes.len()), 0);
    bytes.extend_from_slice(&(statement.groups.len() as u64).to_le_bytes());
    for group in statement.groups {
        bytes.extend_from_slice(&(group.len() as u64).to_le_bytes());
        for &index in group {
            bytes.extend_from_slice(&u64::from(index).to_le_bytes());
        }
    }
    // Route 2 pair: the split record as the statement's absorb takes it
    // ([`absorb_block_with_digest`]): one machine's bytes are unchanged.
    if let Some(split) = statement.split.as_ref() {
        bytes.extend_from_slice(PAIR_SPLIT_LABEL);
        bytes.extend_from_slice(&pair_split_word(split));
    }
    bytes
}

fn cluster_preprocessed<'a>(
    groups: &[Vec<u32>],
    air_at: impl Fn(usize) -> Option<AirRef<'a>>,
) -> Result<Vec<Vec<Mle<F>>>, Error> {
    groups
        .iter()
        .flatten()
        .map(|&i| {
            let air = air_at(i as usize).ok_or_else(|| {
                Error::Prover(format!("cluster statement has no AIR for table {i}"))
            })?;
            preprocessed_mles(air)
        })
        .collect()
}

type BlockReplay = (multilinear_block::InprocWorkers, Vec<Vec<u8>>);

fn block_phase_b_statement(
    inproc: Option<multilinear_block::InprocWorkers>,
    transcript: &mut impl IsTranscript<E>,
    statement: BlockStatement<'_>,
    tag: &[u8],
    elf_bytes: &[u8],
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<Option<BlockReplay>, Error> {
    if let Some(workers) = inproc {
        let calls =
            block_statement_calls(statement, tag, elf_bytes, config).map_err(Error::Prover)?;
        return Ok(Some((workers, calls)));
    }
    absorb_block(
        transcript,
        tag,
        elf_bytes,
        statement.public_output,
        statement.table_counts,
        &fused_statement_words(statement.word_memory, statement.call_tables),
        statement.num_private_input_pages,
        statement.runtime_page_ranges,
        statement.table_num_vars,
        config,
        statement.groups,
        statement.split.as_ref(),
    );
    Ok(None)
}

/// A stale `LAMBDA_VM_CARD_ROWS` word (`derive`, `1`, `registers`, or any
/// word the uploads do not take) refuses the block prove with an error that
/// names the values it takes; `off`, `order`, `words` and unset prove.
#[cfg(all(test, feature = "cuda"))]
mod card_rows_refusal_tests;

#[cfg(test)]
mod memory_target_tests;

/// The knob of [`phase_b_many_first`].
const PHASE_B_MANY_FIRST_ENV: &str = "LAMBDA_VM_PHASE_B_MANY_FIRST";

/// Whether phase B takes the group of the most tables first: a deviation's
/// choice, else `LAMBDA_VM_PHASE_B_MANY_FIRST` (off by default). Every order
/// proves the same bytes ([`multilinear_block::block_prove_in_order`]); what
/// moves is when each group's parts reach a level proved beside phase B. The
/// group of the most tables (the page tables', hundreds of them) is the one a
/// level takes longest to land; taken first, it lands while phase B still
/// runs instead of after it ends.
fn phase_b_many_first(deviation: Option<bool>) -> Result<bool, Error> {
    match deviation {
        Some(on) => Ok(on),
        None => parse_phase_b_many_first(std::env::var(PHASE_B_MANY_FIRST_ENV).ok().as_deref()),
    }
}

/// `LAMBDA_VM_PHASE_B_MANY_FIRST`: unset, empty or `0` (the default) keeps
/// phase B's own order; `1` takes the group of the most tables first.
/// Anything else refuses the prove.
fn parse_phase_b_many_first(value: Option<&str>) -> Result<bool, Error> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(Error::Prover(format!(
            "{PHASE_B_MANY_FIRST_ENV}={v}: 0 (the default: phase B's own order) or 1 (the group of \
             the most tables first)"
        ))),
    }
}

/// The group of the most tables (the first such, by index), or `None` with
/// no group.
fn group_of_most_tables(groups: &[Vec<u32>]) -> Option<usize> {
    groups
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| a.len().cmp(&b.len()).then(j.cmp(i)))
        .map(|(g, _)| g)
}

/// `W3_PROBE_FIRST_GROUPS=g,g,…`, a measurement probe read only in a
/// `diagnostics` build ([`multilinear::diagnostic_value`]):
/// phase B takes these groups first, in this order, then the others in its own.
/// Every order proves the same bytes ([`multilinear_block::block_prove_in_order`]).
/// A word that is not a list of group indices is an error.
fn probe_first_groups() -> Result<Option<Vec<usize>>, Error> {
    let Some(value) = multilinear::diagnostic_value("W3_PROBE_FIRST_GROUPS") else {
        return Ok(None);
    };
    value
        .split(',')
        .map(|g| g.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
        .map_err(|_| {
            Error::Prover(format!(
                "W3_PROBE_FIRST_GROUPS={value}: group indices, comma-separated"
            ))
        })
}

/// `first`, then the rest of `order` in its order. Refuses a group `order`
/// does not hold or one named twice, so the result is a permutation of `order`.
fn put_first(first: &[usize], order: Vec<usize>) -> Result<Vec<usize>, String> {
    let mut taken = vec![false; order.len()];
    for &g in first {
        match taken.get_mut(g) {
            None => {
                return Err(format!(
                    "W3_PROBE_FIRST_GROUPS: no group {g} of {}",
                    order.len()
                ));
            }
            Some(t) if *t => return Err(format!("W3_PROBE_FIRST_GROUPS: group {g} named twice")),
            Some(t) => *t = true,
        }
    }
    Ok(first
        .iter()
        .copied()
        .chain(order.into_iter().filter(|&g| !taken[g]))
        .collect())
}

/// Phase B's order when live regeneration rebuilds tables: the groups it
/// rebuilds nothing of first, then the first `lead` groups of the streamed
/// chunks' class (class 0), then the others of both classes interleaved by
/// their cells ([`multilinear_block::interleaved_order`]). Each class's groups
/// stay in group order. The rest's regenerator (class 1) starts with phase B
/// and its first group's tables take it about a second and a half, while the
/// streamed chunks' has started before; taken second, the rest's first group
/// waits for them ([`regen::regen_lead`]). With `lead` 0, or no group of the
/// rest's class, it is the interleave's order.
fn led_order(classes: &[Option<usize>], cells: &[u64], lead: usize) -> Vec<usize> {
    let rest = classes.contains(&Some(1));
    let led: Vec<usize> = (0..classes.len())
        .filter(|&g| classes[g] == Some(0))
        .take(if rest { lead } else { 0 })
        .collect();
    if led.is_empty() {
        return multilinear_block::interleaved_order(classes, cells);
    }
    // The interleave puts every group with no class first, in group order:
    // with the led groups' class masked, those are the groups phase B rebuilds
    // nothing of and the led ones. The first kind goes first.
    let mut masked = classes.to_vec();
    for &g in &led {
        masked[g] = None;
    }
    let order = multilinear_block::interleaved_order(&masked, cells);
    let front = masked
        .iter()
        .filter(|c| c.is_none())
        .count()
        .min(order.len());
    let (unclassed, interleaved) = order.split_at(front);
    unclassed
        .iter()
        .copied()
        .filter(|&g| classes[g].is_none())
        .chain(led.iter().copied())
        .chain(interleaved.iter().copied())
        .collect()
}

#[cfg(test)]
mod led_order_tests;

/// Each group's cells, from its own tables: `shapes` is in AIR order and a
/// group lists its tables' AIR indices, which phase A's packer does not keep
/// contiguous (a group of streamed CPU and MEMW_R chunks sits between rest
/// families in AIR order). Phase B's interleave and its readout weigh the
/// groups by these.
fn group_cells(shapes: &[(usize, usize)], groups: &[Vec<u32>]) -> Vec<u64> {
    groups
        .iter()
        .map(|group| {
            group
                .iter()
                .filter_map(|&i| shapes.get(i as usize))
                .map(|&(w, n)| (w as u64) << n)
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod group_cells_tests;

#[cfg(test)]
mod rest_order_tests;

#[cfg(test)]
mod keccak_rnd_first_tests;

#[cfg(test)]
mod producer_report_tests;

#[cfg(test)]
mod packer_tests;

#[cfg(test)]
mod walkers_knob_tests;

#[cfg(test)]
mod air_input_tests;

#[cfg(test)]
mod p4_rows_knob_tests;

#[cfg(test)]
mod rest_slide_knob_tests;

#[cfg(test)]
mod drop_tests;

#[cfg(test)]
mod records_layout_tests;

#[cfg(test)]
mod rest_airs_beside_tests;

#[cfg(test)]
mod phase_b_many_first_tests;

#[cfg(test)]
mod close_before_bitwise_tests;

#[cfg(test)]
mod narrow_commit_tests;

#[cfg(test)]
mod pack_plan_tests;
