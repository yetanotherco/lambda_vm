//! Proves execution of RISC-V ELF programs with a BLAKE3 WHIR base
//! and recursion levels.
// The 160-bit suite's test build compiles out the 128-bit suite's test modules (their BLAKE3 and
// cubic fixtures); the test helpers they share read as dead there. The default suite's lint keeps
// dead code honest.
#![cfg_attr(all(test, feature = "blake2b-320"), allow(dead_code))]

#[cfg(all(target_arch = "riscv64", feature = "test-faults"))]
compile_error!("the RISC-V verifier cannot be built with test-faults");

// The canonical tiers without design B's release format are the 160-bit suite's only: under BLAKE3
// `canon-tiers` comes with `designb-v3` (no release ships the set alone).
#[cfg(all(
    feature = "canon-tiers",
    not(feature = "designb-v3"),
    not(feature = "blake2b-320")
))]
compile_error!("feature canon-tiers without designb-v3 is the 160-bit suite's (with blake2b-320)");

/// Refuse to ship a host executable linked to the fault-enabled prover.
#[doc(hidden)]
#[macro_export]
#[cfg(feature = "test-faults")]
macro_rules! require_production_build {
    () => {
        compile_error!("the release CLI and its verifier cannot be built with test-faults");
    };
}

#[doc(hidden)]
#[macro_export]
#[cfg(not(feature = "test-faults"))]
macro_rules! require_production_build {
    () => {};
}

pub mod alloc_purge;
pub(crate) mod b2h;
/// Lane 125: the chain-code stamp's rule (`prover/build.rs` includes the same file), for its tests.
#[cfg(test)]
#[path = "../chain_code.rs"]
mod chain_code;
// The block prover runs its phases on threads and rayon: a host prover, built
// with `parallel` (the guests take the crate without it).
#[cfg(feature = "parallel")]
pub mod base_only;
#[cfg(feature = "parallel")]
pub mod block_whir;
pub mod call_tables;
// The `cli worker` / `cli prove --topology` / `cli verify --statement` roles.
#[cfg(feature = "parallel")]
pub mod cluster_runner;
pub mod constraints;
#[cfg(feature = "debug-checks")]
mod debug_report;
pub mod env_words;
mod genesis;
pub mod hash_pin;
pub mod lfm;

/// The WHIR opening chains this process has verified so far (an accounting count: a file's
/// chain inventory is the difference across its verification).
pub fn chains_verified() -> usize {
    multilinear::whir_chain::CHAINS_VERIFIED.load(std::sync::atomic::Ordering::Relaxed)
}
/// The level-1 bodies that verifies of this process derived themselves because no release file holds
/// them: a count over all verifies since the process began, so one verify's is the difference across it,
/// with no other verify running. A body that an earlier verify derived and the process kept is counted
/// again by each proof that needs it. A refused proof counts too if level 1 was derived; the `cli` prints
/// the count of a proof that verifies, and for a refused one only the log line `DBV LOCAL BODIES` tells.
///
/// Under a ROM that holds any body it is 0 for a block of the forms the ROM was made for. One above 0 on
/// every block means that this build derives other bodies than the release's, or that the ROM is not
/// this program's.
pub fn bodies_derived() -> usize {
    BODIES_DERIVED.load(std::sync::atomic::Ordering::Relaxed)
}
/// See [`bodies_derived`].
pub(crate) static BODIES_DERIVED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// The K / C groups and piece-holding groups of level 1 that this process's verifies found not to fit what
/// the pinned bundle holds for them, over all verifies since the process began. Each was found by the walk
/// itself, or by a second pass ([`second_passes`]), and the group's own run was used in its place; the log
/// line `DBV REPLAY MISFIT` names the group, both keys and what differed. One above 0 means
/// that the release holds a record that does not stand for what its key says: report it. One verify's is
/// the difference across it, with no other verify running.
pub fn replay_misfits() -> usize {
    REPLAY_MISFITS.load(std::sync::atomic::Ordering::Relaxed)
}
pub(crate) static REPLAY_MISFITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// The second passes this process's verifies made: files refused at level 1, above it or by the last proof's
/// layer relation, after a first pass that took recorded groups by key alone. A wrong proof has one too, and
/// is refused by it again.
pub fn second_passes() -> usize {
    SECOND_PASSES.load(std::sync::atomic::Ordering::Relaxed)
}
/// The files this process's verifies refused in a first pass that had taken recorded groups by key alone,
/// wherever the refusal came from. Most are wrong files. A recorded group that does not fit its record gives
/// such a refusal too, and a second pass tells the two apart. Where there is none, the file is a wrong one,
/// or the full check or the release gate refused it: the log line `DBV BY KEY` says which.
pub fn refused_after_records() -> usize {
    REFUSED_AFTER_RECORDS.load(std::sync::atomic::Ordering::Relaxed)
}
pub(crate) static REFUSED_AFTER_RECORDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
pub(crate) static SECOND_PASSES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
pub mod multilinear_prove;
mod paged_mem;
pub use stark::profile_markers;
pub mod recursion;
pub mod security_posture;
#[cfg(feature = "parallel")]
pub mod setup;
mod statement;
pub mod table_airs;
pub mod tables;
pub mod test_utils;
#[cfg(test)]
pub mod tests;
#[cfg(test)]
pub mod whir_identity;
pub mod zf_format;

// The lib's test harness runs the allocator the shipped binary runs
// (`bin/cli/src/main.rs` installs the same one), so every host-memory number a
// `cargo test --lib` measurement produces is a production-allocator number.
// Under the platform allocator the same proves read up to 13 GiB higher at the
// wrap's q=41 rung: glibc kept freed arena chunks resident, and the run
// measured the allocator, not the prover. Integration tests are separate
// crates: each installs its own allocator or runs the platform's.
#[cfg(test)]
#[global_allocator]
static TEST_ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

// And the options the shipped binary compiles in
// ([`alloc_purge::NEVER_PURGE_CONF`]: never purge, and on Linux transparent
// huge pages), so a timing run of this harness with no environment runs the
// CLI's allocator posture rather than jemalloc's defaults.
// `_RJEM_MALLOC_CONF` still overrides it. Read back by
// `alloc_purge::tests::the_lib_tests_run_the_clis_allocator_options`.
#[cfg(test)]
#[allow(non_upper_case_globals)]
#[unsafe(export_name = "_rjem_malloc_conf")]
static malloc_conf: Option<&'static core::ffi::c_char> =
    Some(unsafe { &*(alloc_purge::NEVER_PURGE_CONF.as_ptr() as *const core::ffi::c_char) });

use std::fmt;
use std::sync::Arc;

use executor::elf::Elf;
use math::field::element::FieldElement;
use stark::traits::AIR;

use crate::table_airs::{
    E, F, VmAir, create_bitwise_air, create_branch_air, create_bytewise_air, create_cpu_air,
    create_cpu32_air, create_decode_air, create_dvrm_air, create_ecdas_air, create_eq_air,
    create_halt_air, create_keccak_rc_air, create_keccak_rnd_air, create_lt_air, create_mul_air,
    create_register_air, create_register_residual_air, create_shift_air,
};
pub use crate::tables::MaxRowsConfig;
use crate::tables::bitwise;
use crate::tables::decode;
use crate::tables::register;
use crate::tables::trace_builder::Traces;
use crate::tables::types::BusId;

#[cfg(test)]
thread_local! {
    /// The page tables (PAGE_W) [`VmAirs::with_word_memory_at`] built on this
    /// thread: a test reads it around a frame.
    pub(crate) static PAGE_AIRS_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The LOCAL_BYTES AIRs [`VmAirs::with_local_bytes`] built on this
    /// thread: a test reads it around a frame.
    pub(crate) static LOCAL_BYTES_AIRS_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Re-exported for downstream hosts: the commitment type and the proof-options
// types that name the proof parameters.
pub use stark::config::Commitment;
pub use stark::proof::options::{GoldilocksCubicProofOptions, ProofOptions};

/// A run-length encoded range of contiguous zero-initialized 4KB pages.
///
/// Represents `count` contiguous pages starting at `base`, used for
/// runtime-allocated memory (stack, heap) not covered by ELF segments.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct RuntimePageRange {
    /// Base address of the first page (4KB-aligned).
    pub base: u64,
    /// Number of contiguous 4KB pages starting at `base`.
    pub count: u64,
}

/// Number of tables that contribute exactly one sub-proof regardless of
/// `TableCounts`: bitwise, decode, halt, keccak_rc, register. The accelerator
/// chips are counted instead — a run that never calls one carries no table for
/// it. COPY is one of them here (main keeps it fixed): a block proof cuts it into
/// tables of a fixed height, so it needs a count ([`TableCounts::copy`]).
///
/// HALT is the exception, and the reason this is not simply "always": a
/// continuation epoch carries it only when it is the final one, so `verify_epoch`
/// sizes non-final epochs with `FIXED_TABLE_COUNT - 1`. Any caller computing an
/// expected sub-proof count for a continuation epoch must do the same.
///
/// ⚠ Every always-on table costs every proof a near-empty AIR even when the
/// workload never touches it (the EC-campaign lesson, PR #871). BLAKE3 was
/// always-on for one release and that bill came due: on a real block it cost
/// the recursion wrap +31.2% of its trace cells and +44% of its peak memory,
/// out of a table carrying 0.035% of the epoch's own cells. It left this count,
/// and the accelerator chips became counted tables for the same reason
/// ([`TableCounts::validate`] says why omitting such a table is sound).
pub const FIXED_TABLE_COUNT: usize = 5;

/// How many sub-proofs each counted table contributes. Chunked chips report
/// their chunk count; the accelerators are not chunked and report 0 or 1 (see
/// `validate`). The verifier needs this to reconstruct matching AIRs.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct TableCounts {
    pub cpu: usize,
    pub lt: usize,
    pub memw: usize,
    pub memw_aligned: usize,
    pub load: usize,
    pub mul: usize,
    pub dvrm: usize,
    pub shift: usize,
    pub branch: usize,
    pub memw_register: usize,
    // Auxiliary ALU / memory / CPU32 dispatch chips
    pub eq: usize,
    pub bytewise: usize,
    pub store: usize,
    pub cpu32: usize,
    // Accelerator chips. One table each when the run reaches them, none when it
    // does not; they are counted rather than fixed so the count can later become
    // a real chunk count without moving the statement encoding again.
    pub keccak: usize,
    pub keccak_rnd: usize,
    pub ecsm: usize,
    pub ecdas: usize,
    pub hint: usize,
    /// COPY tables: memcpy, memmove, memset and the `write` syscall's bytes.
    /// 0 or 1 here ([`TableCounts::validate`]); a block proof cuts COPY into
    /// tables of a fixed height and bounds the count itself. Zero is sound by
    /// the argument [`TableCounts::blake3`] spells out: the CPU's Ecall sends
    /// for syscalls 64, `-30` and `-31` have no receiver but COPY, and the
    /// verifier closes the Commit bus from the public output, so a run that
    /// wrote or copied anything cannot omit the table.
    pub copy: usize,
    /// The retired BLAKE3 accelerator's tables: none exists. The field stays in
    /// the statement's encoding, and a block's verifier refuses any count but 0
    /// (`block_whir::chip_tables`), as it does `ecsm`, `hint` and `is_wh`.
    pub blake3: usize,
    /// The retired IS_WH range check's tables: none exists (see
    /// [`TableCounts::blake3`]).
    pub is_wh: usize,
    /// ECREC tables (ECDSA public-key recovery): 0 or 1, like the other
    /// accelerators. Zero is sound by the same Ecall-bus argument: ECREC is the
    /// only receiver of the syscall `-12`, so a run that called it cannot omit
    /// the table.
    pub ecrec: usize,
}

impl TableCounts {
    /// Sum of all chunk counts across the split tables, or `None` if they
    /// overflow.
    ///
    /// The counts are prover-supplied and release builds wrap on overflow, so a
    /// plain sum is not enough: the sub-proof cross-check compares only this
    /// total, and a wrapped one lets a single astronomically large field pass it
    /// and reach `VmAirs::new`, which sizes a `Vec` from that field directly.
    pub fn total(&self) -> Option<usize> {
        [
            self.cpu,
            self.lt,
            self.memw,
            self.memw_aligned,
            self.load,
            self.mul,
            self.dvrm,
            self.shift,
            self.branch,
            self.memw_register,
            self.eq,
            self.bytewise,
            self.store,
            self.cpu32,
            self.keccak,
            self.keccak_rnd,
            self.ecsm,
            self.ecdas,
            self.hint,
            self.ecrec,
            self.copy,
            self.blake3,
            self.is_wh,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
    }

    /// Validate that the structurally-required tables have at least one chunk.
    ///
    /// CPU drives the run and MEMW_R carries the register file, so a proof
    /// without them describes no execution at all and is rejected here.
    ///
    /// Every other chip is allowed a zero count: an epoch that runs no
    /// multiplication has no MUL table, and paying a padded sub-proof for it
    /// costs a full commitment, FRI chain and OOD opening set.
    ///
    /// What keeps a zero count honest is the LogUp bus, not this check. A chip
    /// influences the run only through its bus interactions, and none of the
    /// optional chips carries boundary constraints of its own, so one with no
    /// rows contributes zero to the bus and removing it changes nothing. (The
    /// mandatory tables do constrain boundaries — that is part of why they are
    /// mandatory.) A prover that omits a table whose operations *did* execute
    /// leaves its counterparty's sends unmatched, and the bus-balance check —
    /// summed over the tables that are present — rejects the proof.
    ///
    /// Two things that argument needs, both pinned by tests. Each omitted table
    /// must be a bus participant (`every_table_participates_in_the_bus`), and
    /// the term left unmatched must sit on a bus whose other participants all
    /// have constrained multiplicities — a term whose counterparty is a free
    /// witness, like every range check received by BITWISE, can be cancelled by
    /// lowering that witness, so each optional table must hold a term on a bus
    /// BITWISE does not receive
    /// (`every_optional_table_holds_a_term_bitwise_cannot_absorb`).
    ///
    /// `memw`, `memw_aligned`, `load` and `store` count retired tables: a
    /// block states them 0, and its verifier refuses any other count
    /// (`block_whir::retired_tables`).
    pub fn validate(&self) -> Result<(), Error> {
        let required = [("cpu", self.cpu), ("memw_register", self.memw_register)];
        for (name, count) in required {
            if count == 0 {
                return Err(Error::InvalidTableCounts(format!(
                    "{name} count is 0 — required table must have at least 1 chunk"
                )));
            }
        }
        // The accelerators are not chunked: `generate_optional` emits
        // one table or none, so a count above 1 is a shape no prover can produce.
        // The sub-proof cross-check constrains only the *total*, so on its own it
        // lets an inflated count through whenever another count is
        // lowered to match; this pins the per-field shape instead. It is not
        // load-bearing for memory safety — both verifiers run the cross-check
        // before any count sizes an AIR set — and if one of them ever becomes
        // chunked, this list is what changes. The retired tables' counts
        // (`ecsm`, `hint`, `blake3`, `is_wh`) stay listed: a block's verifier
        // refuses any count of them but 0 (`block_whir::chip_tables`).
        let at_most_one = [
            ("keccak", self.keccak),
            ("keccak_rnd", self.keccak_rnd),
            ("ecsm", self.ecsm),
            ("ecdas", self.ecdas),
            ("hint", self.hint),
            ("ecrec", self.ecrec),
            ("copy", self.copy),
            ("blake3", self.blake3),
            ("is_wh", self.is_wh),
        ];
        for (name, count) in at_most_one {
            if count > 1 {
                return Err(Error::InvalidTableCounts(format!(
                    "{name} count is {count} — this table is not chunked"
                )));
            }
        }
        Ok(())
    }
}

/// Error type for the prover crate.
#[derive(Clone, Debug)]
pub enum Error {
    /// Failed to load ELF binary
    ElfLoad(String),
    /// Instruction not found for a given PC address
    MissingInstruction(u64),
    /// Program does not contain an ECALL (halt) instruction
    MissingHaltEcall,
    /// Executor failed (setup or runtime error)
    Execution(String),
    /// STARK proving failed
    Prover(String),
    /// A lost TCP peer that can be reconnected for a fresh cluster attempt.
    ClusterTransport(String),
    /// A TCP worker refused at the handshake: another build, settings or
    /// release files. Connecting again cannot help, so it is not retried.
    ClusterRefused(String),
    /// A TCP worker (its index, if one is known) that did not answer within a
    /// phase's limit. Not retried: each wait costs the whole limit.
    ClusterStalled(Option<usize>, String),
    /// A TCP worker (its index, if known) that reported its part of the
    /// attempt failed. Not retried.
    ClusterFailed(Option<usize>, String),
    /// A block that cannot be proved on several cards though one may prove it: why. A cluster's coordinator
    /// answers it with a proof made on its own card.
    OneCard(String),
    /// Proof contains invalid table_counts (e.g. zero for a required table)
    InvalidTableCounts(String),
    /// A non-final continuation epoch contains the program-terminating
    /// instruction. The terminating instruction must be in the final epoch.
    HaltInNonFinalEpoch,
    /// Recursion host-side helper failed (guest-input encoding or
    /// commitment recompute — see the `recursion` module).
    Recursion(String),
    /// The proof's `runtime_page_ranges` do not describe a well-formed page
    /// layout: unaligned or overflowing base, zero count, more pages than the
    /// proof can hold, or two pages covering the same address.
    MalformedPageLayout(String),
    /// A timestamp would reach 2^32, past the CPU's 32-bit clock: the run's
    /// buses cannot balance (`tables::trace_builder::clock`).
    ClockPastLimit(String),
    /// A block statement lists more runtime pages than a block holds
    /// ([`block_whir::BLOCK_MAX_RUNTIME_PAGES`]).
    RuntimePagesPastCap { pages: u64, cap: u64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ElfLoad(msg) => write!(f, "ELF load error: {msg}"),
            Error::MissingInstruction(pc) => write!(f, "instruction not found for PC {pc:#x}"),
            Error::MissingHaltEcall => {
                write!(f, "program does not contain an ECALL (halt) instruction")
            }
            Error::Execution(msg) => write!(f, "execution error: {msg}"),
            Error::Prover(msg)
            | Error::ClusterTransport(msg)
            | Error::ClusterRefused(msg)
            | Error::ClusterStalled(_, msg)
            | Error::ClusterFailed(_, msg) => {
                write!(f, "proving error: {msg}")
            }
            Error::OneCard(why) => write!(f, "the block cannot be proved on several cards: {why}"),
            Error::InvalidTableCounts(msg) => write!(f, "invalid table_counts: {msg}"),
            Error::HaltInNonFinalEpoch => {
                write!(
                    f,
                    "the program-terminating instruction must be in the final epoch"
                )
            }
            Error::Recursion(msg) => write!(f, "recursion helper error: {msg}"),
            Error::MalformedPageLayout(msg) => write!(f, "malformed page layout: {msg}"),
            Error::ClockPastLimit(msg) => write!(f, "clock past its limit: {msg}"),
            Error::RuntimePagesPastCap { pages, cap } => write!(
                f,
                "the statement lists {pages} runtime pages; a block holds at most {cap}"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// Type alias for AIR-trace-public-inputs triples used in multi-table proving.
pub type AirTracePair<'a> = (
    &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
    &'a mut stark::trace::TraceTable<F, E>,
    &'a (),
);

/// A family of tables in sub-proof order (audit pin N4-2): ONE order, [`AIR_FAMILY_ORDER`], that
/// [`VmAirs::air_refs`], [`cpu_proof_start`], `block_whir::first_page_index` and route 2's AIR-free
/// frame all read, so no position is a side effect of building the AIRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AirFamily {
    Bitwise,
    Decode,
    KeccakRc,
    Register,
    Halt,
    Copy,
    Keccak,
    KeccakRnd,
    Ecdas,
    Ecrec,
    Cpu,
    Lt,
    Shift,
    Mul,
    Dvrm,
    Branch,
    Page,
    MemwRegister,
    Eq,
    Bytewise,
    /// The word memory tables of word kind `k` (`VmAirs::word_tables[k]`).
    Word(usize),
    Cpu32,
    Call,
    LocalBytes,
}

/// The sub-proof order of the table families (see [`AirFamily`]).
pub(crate) const AIR_FAMILY_ORDER: [AirFamily; 30] = [
    AirFamily::Bitwise,
    AirFamily::Decode,
    AirFamily::KeccakRc,
    AirFamily::Register,
    AirFamily::Halt,
    AirFamily::Copy,
    AirFamily::Keccak,
    AirFamily::KeccakRnd,
    AirFamily::Ecdas,
    AirFamily::Ecrec,
    AirFamily::Cpu,
    AirFamily::Lt,
    AirFamily::Shift,
    AirFamily::Mul,
    AirFamily::Dvrm,
    AirFamily::Branch,
    AirFamily::Page,
    AirFamily::MemwRegister,
    AirFamily::Eq,
    AirFamily::Bytewise,
    AirFamily::Word(0),
    AirFamily::Word(1),
    AirFamily::Word(2),
    AirFamily::Word(3),
    AirFamily::Word(4),
    AirFamily::Word(5),
    AirFamily::Word(6),
    AirFamily::Cpu32,
    AirFamily::Call,
    AirFamily::LocalBytes,
];

/// The sub-proof index of `family`'s first table: the tables of every family before it in
/// [`AIR_FAMILY_ORDER`], `count` giving each family's number of tables.
pub(crate) fn family_start(family: AirFamily, count: impl Fn(AirFamily) -> usize) -> usize {
    AIR_FAMILY_ORDER
        .iter()
        .take_while(|&&f| f != family)
        .map(|&f| count(f))
        .sum()
}

/// A block's table counts by family, everything [`table_names`] needs: the statement's counts,
/// HALT, the word tables' counts, the call tables, the page tables and the LOCAL_BYTES count.
pub(crate) struct FamilyCounts<'a> {
    pub table_counts: &'a TableCounts,
    pub include_halt: bool,
    pub words: [usize; 7],
    pub calls: &'a [(call_tables::CallTable, usize)],
    pub page_tables: &'a [crate::tables::page_w::PageTable],
    pub local: usize,
}

impl FamilyCounts<'_> {
    /// The tables of `family`.
    pub(crate) fn count(&self, family: AirFamily) -> usize {
        let c = self.table_counts;
        match family {
            AirFamily::Bitwise | AirFamily::Decode | AirFamily::KeccakRc | AirFamily::Register => 1,
            AirFamily::Halt => usize::from(self.include_halt),
            AirFamily::Copy => c.copy,
            AirFamily::Keccak => c.keccak,
            AirFamily::KeccakRnd => c.keccak_rnd,
            AirFamily::Ecdas => c.ecdas,
            AirFamily::Ecrec => c.ecrec,
            AirFamily::Cpu => c.cpu,
            AirFamily::Lt => c.lt,
            AirFamily::Shift => c.shift,
            AirFamily::Mul => c.mul,
            AirFamily::Dvrm => c.dvrm,
            AirFamily::Branch => c.branch,
            AirFamily::Page => self.page_tables.len(),
            AirFamily::MemwRegister => c.memw_register,
            AirFamily::Eq => c.eq,
            AirFamily::Bytewise => c.bytewise,
            AirFamily::Word(k) => self.words.get(k).copied().unwrap_or(0),
            AirFamily::Cpu32 => c.cpu32,
            AirFamily::Call => self.calls.iter().map(|&(_, n)| n).sum(),
            AirFamily::LocalBytes => self.local,
        }
    }
}

/// Every table's name in sub-proof order ([`AIR_FAMILY_ORDER`]), from the counts alone: the name
/// each AIR builder gives its table (`block_airs`, `with_word_memory_at`, `with_call_tables`,
/// `with_local_bytes`). The AIR frame refuses an AIR set whose names are not these, so the
/// name-based frame checks read the same names with or without the AIRs (route 2's AIR-free
/// frame, design N3).
pub(crate) fn table_names(fc: &FamilyCounts<'_>) -> Vec<String> {
    let mut out = Vec::new();
    let run = |out: &mut Vec<String>, family: &str, n: usize| {
        out.extend((0..n).map(|i| format!("{family}[{i}]")));
    };
    for &family in &AIR_FAMILY_ORDER {
        let n = fc.count(family);
        match family {
            AirFamily::Bitwise => out.push("BITWISE".into()),
            AirFamily::Decode => out.push("DECODE".into()),
            AirFamily::KeccakRc => out.push("KECCAK_RC".into()),
            AirFamily::Register => out.push("REGISTER".into()),
            AirFamily::Halt => out.extend((0..n).map(|_| "HALT".to_string())),
            AirFamily::Copy => run(&mut out, tables::copy_w::NAME, n),
            AirFamily::Keccak => run(&mut out, tables::keccak_w::NAME, n),
            AirFamily::KeccakRnd => run(&mut out, "KECCAK_RND", n),
            AirFamily::Ecdas => run(&mut out, "ECDAS", n),
            AirFamily::Ecrec => run(&mut out, tables::ecrec_w::NAME, n),
            AirFamily::Cpu => run(&mut out, "CPU", n),
            AirFamily::Lt => run(&mut out, "LT", n),
            AirFamily::Shift => run(&mut out, "SHIFT", n),
            AirFamily::Mul => run(&mut out, "MUL", n),
            AirFamily::Dvrm => run(&mut out, "DVRM", n),
            AirFamily::Branch => run(&mut out, "BRANCH", n),
            AirFamily::Page => out.extend(fc.page_tables.iter().map(|t| t.name())),
            AirFamily::MemwRegister => run(&mut out, "MEMW_R", n),
            AirFamily::Eq => run(&mut out, "EQ", n),
            AirFamily::Bytewise => run(&mut out, "BYTEWISE", n),
            AirFamily::Word(k) => run(&mut out, tables::word_cpu::WORD_TABLES[k], n),
            AirFamily::Cpu32 => run(&mut out, "CPU32", n),
            AirFamily::Call => {
                for &(kind, count) in fc.calls {
                    run(&mut out, kind.name(), count);
                }
            }
            AirFamily::LocalBytes => run(&mut out, "LOCAL_BYTES", n),
        }
    }
    out
}

/// The tables a statement's counts give a family that comes before the CPU tables, `None` for a
/// family after them (their counts are not all in [`TableCounts`]).
fn family_count_before_cpu(
    family: AirFamily,
    include_halt: bool,
    table_counts: &TableCounts,
) -> Option<usize> {
    Some(match family {
        AirFamily::Bitwise | AirFamily::Decode | AirFamily::KeccakRc | AirFamily::Register => 1,
        AirFamily::Halt => usize::from(include_halt),
        AirFamily::Copy => table_counts.copy,
        AirFamily::Keccak => table_counts.keccak,
        AirFamily::KeccakRnd => table_counts.keccak_rnd,
        AirFamily::Ecdas => table_counts.ecdas,
        AirFamily::Ecrec => table_counts.ecrec,
        _ => return None,
    })
}

/// Sub-proof index of the first CPU table ([`family_start`] of [`AirFamily::Cpu`]) for a proof's
/// declared `table_counts`: the four fixed tables (BITWISE, DECODE, KECCAK_RC, REGISTER), HALT
/// (when included), the counted COPY, KECCAK, KECCAK_RND, ECDAS and ECREC tables first.
pub(crate) fn cpu_proof_start(include_halt: bool, table_counts: &TableCounts) -> usize {
    family_start(AirFamily::Cpu, |f| {
        family_count_before_cpu(f, include_halt, table_counts)
            .expect("every family before CPU is counted")
    })
}

/// The CPU tables' heights of a built trace set, for [`VmAirs::new`].
#[cfg(test)]
pub(crate) fn cpu_heights_from_traces(traces: &Traces) -> Vec<usize> {
    traces.cpus.iter().map(|t| t.num_rows()).collect()
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, every LOCAL_BYTES AIR the frame builds takes
    /// these interactions in place of its three receivers (a LOCAL_BYTES of
    /// another definition, for the tests of the plan's static check).
    pub(crate) static LOCAL_BYTES_INTERACTIONS_FOR_TEST: std::cell::RefCell<Option<Vec<stark::lookup::BusInteraction>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, every HALT AIR the frame builds is the shifted variant
    /// ([`crate::table_airs::create_shifted_halt_air`]): a concrete shifted AIR for the route-2
    /// admission tests (`l1_kind_rules::check_no_shift`).
    pub(crate) static SHIFTED_HALT_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// All VM AIR instances, grouped by table.
pub(crate) struct VmAirs {
    pub cpus: Vec<VmAir>,
    pub bitwise: VmAir,
    pub lts: Vec<VmAir>,
    pub shifts: Vec<VmAir>,
    pub decode: VmAir,
    pub muls: Vec<VmAir>,
    pub dvrms: Vec<VmAir>,
    pub branches: Vec<VmAir>,
    pub halt: VmAir,
    pub copies: Vec<VmAir>,
    pub keccaks: Vec<VmAir>,
    pub keccak_rnds: Vec<VmAir>,
    pub keccak_rc: VmAir,
    pub ecdases: Vec<VmAir>,
    pub ecrecs: Vec<VmAir>,
    pub register: VmAir,
    /// The page tables ([`Self::with_word_memory_at`]): PAGE_W's, one a
    /// page table of the block's page list.
    pub pages: Vec<VmAir>,
    pub memw_registers: Vec<VmAir>,
    /// Whether the HALT table participates in this proof. False for intermediate
    /// continuation epochs, which do not terminate the program.
    pub include_halt: bool,
    // Auxiliary ALU / memory / CPU32 dispatch chips
    pub eqs: Vec<VmAir>,
    pub bytewises: Vec<VmAir>,
    pub cpu32s: Vec<VmAir>,
    /// The block format's LOCAL_BYTES tables (`tables::local_bytes`), one a
    /// group that holds a local sender, after every other table in
    /// [`Self::air_refs`] order; none outside the format's local lookups.
    /// They have no trace of their own in [`Traces`]: the block's prover
    /// builds each from its group's counts.
    pub local_bytes: Vec<VmAir>,
    /// The word memory tables ([`Self::with_word_memory`]), one list a family
    /// in [`crate::tables::word_cpu::WORD_TABLES`]' order.
    pub word_tables: [Vec<VmAir>; 7],
    /// The block's call tables ([`Self::with_call_tables`]): each stated kind's
    /// tables, the kinds in increasing order of id, after CPU32's and before
    /// the LOCAL_BYTES tables in [`Self::air_refs`] order.
    pub call_tables: Vec<VmAir>,
}

/// The verifier-known register files used to rebuild REGISTER's preprocessed
/// columns on the WHIR path.
pub struct RegisterPreprocessed<'a> {
    pub init: &'a [u32],
    pub fini: &'a [u32],
}

/// The register files for a block's entry and halted state.
pub(crate) struct RegisterFiles {
    init: Vec<u32>,
    fini: Vec<u32>,
}

impl RegisterFiles {
    pub(crate) fn new(init: Vec<u32>, fini: Vec<u32>) -> Self {
        Self { init, fini }
    }

    pub(crate) fn halted(entry_point: u64, committed_bytes: u32) -> Self {
        Self::new(
            register::register_init_from_entry_point(entry_point),
            register::halted_fini(committed_bytes),
        )
    }

    pub(crate) fn preprocessed(&self) -> RegisterPreprocessed<'_> {
        RegisterPreprocessed {
            init: &self.init,
            fini: &self.fini,
        }
    }
}

/// The CPU tables' heights a block states and REGISTER's halted file, checked:
/// what [`block_airs`] builds the block's AIRs from. The heights fix every CPU
/// timestamp (each table's base, `tables::cpu::timestamp_bases`) and the final PC
/// timestamp, so they must respect the per-run row bound before they size
/// anything; x254's final value is the committed byte count, a `u32`.
pub(crate) struct BlockAirInputs {
    cpu_heights: Vec<usize>,
    cpu_start: usize,
    register: RegisterFiles,
    /// The program's instructions and DECODE, when decoded up front
    /// ([`BlockAirInputs::decoded`], the verifier's frame); else
    /// [`block_airs`] decodes them from the ELF.
    decoded: Option<Arc<decode::Decoded>>,
    /// BITWISE's fixed columns made once for the process rather than at every
    /// call ([`BlockAirInputs::with_kept_columns`]).
    kept_bitwise: bool,
}

/// The statement facts [`BlockAirInputs::new`] refuses before it sizes anything, as ONE function
/// that route 2's AIR-free frame runs too (audit pin N4-1): the CPU heights
/// ([`tables::cpu::validate_heights`]: each at least 4 rows, the total within the timestamp range)
/// and the public output (within the executor's cap and `u32`). Returns the committed byte count.
pub(crate) fn check_air_inputs(cpu_heights: &[usize], public_output: &[u8]) -> Result<u32, Error> {
    crate::tables::cpu::validate_heights(cpu_heights)?;
    // The executor's cap on the committed bytes: a longer output has no
    // execution, so no statement may claim one.
    if public_output.len() as u64 > executor::vm::memory::MAX_PUBLIC_OUTPUT_TOTAL_SIZE {
        return Err(Error::InvalidTableCounts(format!(
            "the public output is {} bytes, past the executor's cap of {}",
            public_output.len(),
            executor::vm::memory::MAX_PUBLIC_OUTPUT_TOTAL_SIZE
        )));
    }
    u32::try_from(public_output.len())
        .map_err(|_| Error::InvalidTableCounts("the public output exceeds u32 range".to_string()))
}

impl BlockAirInputs {
    pub(crate) fn new(
        _opts: &ProofOptions,
        program: &Elf,
        cpu_heights: Vec<usize>,
        public_output: &[u8],
    ) -> Result<Self, Error> {
        let committed = check_air_inputs(&cpu_heights, public_output)?;
        Ok(Self {
            cpu_heights,
            cpu_start: 0,
            register: RegisterFiles::halted(program.entry_point, committed),
            decoded: None,
            kept_bitwise: false,
        })
    }

    /// A pair's prover inputs: DECODE's columns from `decoded`, the process's
    /// copy for its program ([`decode::decoded_for_verifier`]), and BITWISE's
    /// made once for the process ([`bitwise::kept_preprocessed_columns`]).
    /// The same columns as made at every call, so the same proofs: the
    /// prover's check of every table it lays out against its AIR's columns
    /// stays, without making them again for each table and block.
    pub(crate) fn with_kept_columns(mut self, decoded: Arc<decode::Decoded>) -> Self {
        self.decoded = Some(decoded);
        self.kept_bitwise = true;
        self
    }

    /// These inputs with `decoded` as the program's DECODE (route 2's catalog block,
    /// `lfm::whir_block::canonical_kind_airs`: the frame's own copy).
    pub(crate) fn with_decoded(mut self, decoded: Arc<decode::Decoded>) -> Self {
        self.decoded = Some(decoded);
        self
    }

    /// These inputs with `program`'s instructions decoded now (`program` is
    /// `elf` loaded; `format` the block format's tag): an executable word
    /// that does not decode is an error here, where [`block_airs`] would
    /// panic. The verifier frames a statement this way, its process keeping
    /// each program's DECODE for the same bytes and format
    /// ([`decode::decoded_for_verifier`]); the prover's ELF has run in the
    /// executor, which refuses such a word before any trace.
    pub(crate) fn decoded(
        mut self,
        program: &Elf,
        elf: &[u8],
        format: &[u8],
    ) -> Result<Self, Error> {
        let decoded = decode::decoded_for_verifier(elf, program, format)
            .map_err(|e| Error::ElfLoad(format!("an executable word does not decode: {e}")))?;
        self.decoded = Some(decoded);
        Ok(self)
    }
}

/// A block's AIRs: every table of `table_counts`, HALT included, the CPU
/// tables at `inputs`' heights, REGISTER's FINI pinned to the halted file,
/// KECCAK_RND's byte checks as `keccak_rnd` sends them and ECDAS's relations
/// in `ecdas`' (the block format's). No
/// page table: [`VmAirs::with_word_memory_at`] adds them.
pub(crate) fn block_airs(
    program: &Elf,
    opts: &ProofOptions,
    table_counts: &TableCounts,
    inputs: &BlockAirInputs,
    keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm,
    ecdas: crate::tables::ecdas::EcdasForm,
) -> VmAirs {
    let mut airs = VmAirs::new_at(
        program,
        inputs.decoded.clone(),
        opts,
        false,
        table_counts,
        &inputs.cpu_heights,
        true,
        inputs.register.preprocessed(),
        inputs.cpu_start,
    );
    if keccak_rnd != crate::tables::keccak_rnd::KeccakRndForm::Full {
        airs.keccak_rnds = (0..airs.keccak_rnds.len())
            .map(|i| {
                Box::new(
                    crate::table_airs::create_keccak_rnd_air_for(opts, keccak_rnd)
                        .with_name(&format!("KECCAK_RND[{i}]")),
                ) as VmAir
            })
            .collect();
    }
    if ecdas != crate::tables::ecdas::EcdasForm::Bytes {
        airs.ecdases = (0..airs.ecdases.len())
            .map(|i| crate::table_airs::create_ecdas_air_for(opts, ecdas, &format!("ECDAS[{i}]")))
            .collect();
    }
    if inputs.kept_bitwise {
        airs.bitwise = Box::new(create_bitwise_air(opts).with_preprocessed_columns(
            bitwise::NUM_PRECOMPUTED_COLS,
            Arc::new(bitwise::kept_preprocessed_columns),
        ));
    }
    airs
}

impl VmAirs {
    /// Build `(air, trace, public_inputs)` triples for [`Prover::multi_prove`].
    pub fn air_trace_pairs<'a>(&'a self, traces: &'a mut Traces) -> Vec<AirTracePair<'a>> {
        // Every chunked table is paired by `zip` below, which stops at the shorter
        // side: an AIR set and a trace set that disagreed would silently prove fewer
        // tables than the statement declares. They are built from the same
        // `TableCounts`, so a mismatch is a bug here, not a shape a proof can carry.
        assert_eq!(
            [
                self.cpus.len(),
                self.lts.len(),
                self.shifts.len(),
                self.muls.len(),
                self.dvrms.len(),
                self.branches.len(),
                self.copies.len(),
                self.keccaks.len(),
                self.keccak_rnds.len(),
                self.ecdases.len(),
                self.ecrecs.len(),
                self.pages.len(),
                self.memw_registers.len(),
                self.eqs.len(),
                self.bytewises.len(),
                self.cpu32s.len(),
                self.word_tables.iter().map(Vec::len).sum::<usize>(),
                self.call_tables.len()
            ],
            [
                traces.cpus.len(),
                traces.lts.len(),
                traces.shifts.len(),
                traces.muls.len(),
                traces.dvrms.len(),
                traces.branches.len(),
                traces.copies.len(),
                traces.keccaks.len(),
                traces.keccak_rnds.len(),
                traces.ecdases.len(),
                traces.ecrecs.len(),
                traces.pages.len(),
                traces.memw_registers.len(),
                traces.eqs.len(),
                traces.bytewises.len(),
                traces.cpu32s.len(),
                traces.word_tables.iter().map(Vec::len).sum::<usize>(),
                traces
                    .call_tables
                    .iter()
                    .map(|(_, t)| t.len())
                    .sum::<usize>()
            ],
            "AIR set and traces disagree on table counts",
        );
        let mut pairs: Vec<AirTracePair<'a>> = vec![
            (self.bitwise.as_ref(), &mut traces.bitwise, &()),
            (self.decode.as_ref(), &mut traces.decode, &()),
            (self.keccak_rc.as_ref(), &mut traces.keccak_rc, &()),
            (self.register.as_ref(), &mut traces.register, &()),
        ];
        if self.include_halt {
            pairs.push((self.halt.as_ref(), &mut traces.halt, &()));
        }
        for (air, trace) in self.copies.iter().zip(traces.copies.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.keccaks.iter().zip(traces.keccaks.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.keccak_rnds.iter().zip(traces.keccak_rnds.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.ecdases.iter().zip(traces.ecdases.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.ecrecs.iter().zip(traces.ecrecs.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.cpus.iter().zip(traces.cpus.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.lts.iter().zip(traces.lts.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.shifts.iter().zip(traces.shifts.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.muls.iter().zip(traces.muls.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.dvrms.iter().zip(traces.dvrms.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.branches.iter().zip(traces.branches.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.pages.iter().zip(traces.pages.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self
            .memw_registers
            .iter()
            .zip(traces.memw_registers.iter_mut())
        {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.eqs.iter().zip(traces.eqs.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.bytewises.iter().zip(traces.bytewises.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        // The word memory tables, right after BYTEWISE's.
        for (airs, traces) in self.word_tables.iter().zip(traces.word_tables.iter_mut()) {
            assert_eq!(
                airs.len(),
                traces.len(),
                "a word family's tables and traces"
            );
            for (air, trace) in airs.iter().zip(traces.iter_mut()) {
                pairs.push((air.as_ref(), trace, &()));
            }
        }
        for (air, trace) in self.cpu32s.iter().zip(traces.cpu32s.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        // The call tables after CPU32's, in both orders: each kind's tables, the
        // kinds in increasing order of id (`Traces::call_tables` holds them so).
        for (air, trace) in self.call_tables.iter().zip(
            traces
                .call_tables
                .iter_mut()
                .flat_map(|(_, t)| t.iter_mut()),
        ) {
            pairs.push((air.as_ref(), trace, &()));
        }

        pairs
    }

    /// Refuses a table set whose CPU tables are not where [`cpu_proof_start`]
    /// reads their heights for `table_counts`: a verifier takes each CPU table's
    /// height, and so its timestamp base and the final PC timestamp, at that
    /// position, so the two must agree in every build, not only under
    /// `debug_assert`.
    pub(crate) fn check_cpu_position(&self, table_counts: &TableCounts) -> Result<(), Error> {
        let refs = self.air_refs();
        let start = cpu_proof_start(self.include_halt, table_counts);
        let in_place = self.cpus.len() == table_counts.cpu
            && start
                .checked_add(self.cpus.len())
                .is_some_and(|end| end <= refs.len())
            && self.cpus.iter().enumerate().all(|(k, cpu)| {
                std::ptr::addr_eq(refs[start + k] as *const _, cpu.as_ref() as *const _)
            });
        if in_place {
            Ok(())
        } else {
            Err(Error::InvalidTableCounts(format!(
                "the CPU tables are not at sub-proof {start}, where their heights are read"
            )))
        }
    }

    /// Collect AIR references for [`Verifier::multi_verify`].
    pub fn air_refs(&self) -> Vec<&dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>> {
        AIR_FAMILY_ORDER
            .iter()
            .flat_map(|&f| self.family(f))
            .map(|air| air.as_ref() as &dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>)
            .collect()
    }

    /// The tables of `family`, in sub-proof order ([`AIR_FAMILY_ORDER`]; HALT only when included).
    pub(crate) fn family(&self, family: AirFamily) -> &[VmAir] {
        match family {
            AirFamily::Bitwise => std::slice::from_ref(&self.bitwise),
            AirFamily::Decode => std::slice::from_ref(&self.decode),
            AirFamily::KeccakRc => std::slice::from_ref(&self.keccak_rc),
            AirFamily::Register => std::slice::from_ref(&self.register),
            AirFamily::Halt if self.include_halt => std::slice::from_ref(&self.halt),
            AirFamily::Halt => &[],
            AirFamily::Copy => &self.copies,
            AirFamily::Keccak => &self.keccaks,
            AirFamily::KeccakRnd => &self.keccak_rnds,
            AirFamily::Ecdas => &self.ecdases,
            AirFamily::Ecrec => &self.ecrecs,
            AirFamily::Cpu => &self.cpus,
            AirFamily::Lt => &self.lts,
            AirFamily::Shift => &self.shifts,
            AirFamily::Mul => &self.muls,
            AirFamily::Dvrm => &self.dvrms,
            AirFamily::Branch => &self.branches,
            AirFamily::Page => &self.pages,
            AirFamily::MemwRegister => &self.memw_registers,
            AirFamily::Eq => &self.eqs,
            AirFamily::Bytewise => &self.bytewises,
            AirFamily::Word(k) => self.word_tables.get(k).map_or(&[], Vec::as_slice),
            AirFamily::Cpu32 => &self.cpu32s,
            AirFamily::Call => &self.call_tables,
            AirFamily::LocalBytes => &self.local_bytes,
        }
    }

    /// The sub-proof index of `family`'s first table in this set ([`family_start`]).
    pub(crate) fn family_start(&self, family: AirFamily) -> usize {
        family_start(family, |f| self.family(f).len())
    }

    /// Create all VM AIR instances. `minimal_bitwise` picks the minimal vs full
    /// 2^20 bitwise preprocessed table. DECODE is always preprocessed.
    /// `table_counts` gives the chunked tables' counts. No page table: the
    /// word memory tables and the page tables come from
    /// [`Self::with_word_memory_at`].
    ///
    /// `register_preprocessed` is the REGISTER table's INIT and FINI columns
    /// (its OFFSET and IS_PC are fixed).
    ///
    /// `cpu_heights` are the CPU tables' heights, in order (`table_counts.cpu` of
    /// them; the trace heights on the prove side, the sub-proofs' trace lengths on
    /// the verify side). They fix each CPU
    /// table's preprocessed TIMESTAMP column and timestamp base, and the final
    /// PC timestamp REGISTER consumes x255 at. Callers check them with
    /// [`tables::cpu::validate_heights`] first.
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub fn new(
        elf: &Elf,
        proof_options: &ProofOptions,
        minimal_bitwise: bool,
        table_counts: &TableCounts,
        cpu_heights: &[usize],
        include_halt: bool,
        register_preprocessed: RegisterPreprocessed<'_>,
    ) -> Self {
        Self::new_at(
            elf,
            None,
            proof_options,
            minimal_bitwise,
            table_counts,
            cpu_heights,
            include_halt,
            register_preprocessed,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_at(
        elf: &Elf,
        decoded: Option<Arc<decode::Decoded>>,
        proof_options: &ProofOptions,
        minimal_bitwise: bool,
        table_counts: &TableCounts,
        cpu_heights: &[usize],
        include_halt: bool,
        register_preprocessed: RegisterPreprocessed<'_>,
        cpu_start: usize,
    ) -> Self {
        assert_eq!(
            cpu_heights.len(),
            table_counts.cpu,
            "one height per CPU table"
        );
        let cpus: Vec<_> = cpu_heights
            .iter()
            .zip(tables::cpu::timestamp_bases(cpu_heights))
            .enumerate()
            .map(|(i, (&height, ts_base))| {
                // TIMESTAMP's column too, for the multilinear verifier (see the
                // REGISTER note below); its root only on the univariate path.
                Box::new(
                    create_cpu_air(
                        proof_options,
                        ts_base + tables::cpu::TIMESTAMP_STRIDE * cpu_start as u64,
                    )
                    .with_name(&format!("CPU[{i}]"))
                    .with_preprocessed_columns(
                        tables::cpu::NUM_PRECOMPUTED_COLS,
                        Arc::new(move || vec![tables::cpu::timestamp_column(height)]),
                    ),
                ) as VmAir
            })
            .collect();
        let total_cpu_rows: u64 = cpu_heights.iter().map(|&h| h as u64).sum();
        let final_pc_ts = tables::cpu::final_pc_timestamp(total_cpu_rows + cpu_start as u64);
        let bitwise: VmAir = if minimal_bitwise {
            // TEST-ONLY BRANCH — must never be reached in production.
            //
            // This BITWISE AIR carries NO preprocessed commitment, so its lookup
            // table's contents are prover-chosen main trace. BITWISE backs
            // `AreBytes` and the byte ALU, so an unpinned table lets a witness
            // "prove" that an arbitrary field element is a byte — the same class of
            // hole as the private-page `OFFSET` one, and a broader one. It is safe
            // today only because every production caller passes `false`
            // (`lib.rs` verify/prove paths and `continuation.rs`); the minimal
            // BITWISE trace exists for unit tests that build the table by hand.
            //
            // A fourth call site passing `true` would reintroduce the hole silently,
            // so if this branch ever needs to be live, give the minimal table its
            // own preprocessed commitment first.
            Box::new(create_bitwise_air(proof_options))
        } else {
            Box::new(create_bitwise_air(proof_options).with_preprocessed_columns(
                bitwise::NUM_PRECOMPUTED_COLS,
                Arc::new(bitwise::preprocessed_columns),
            ))
        };
        let lts: Vec<_> = (0..table_counts.lt)
            .map(|i| {
                Box::new(create_lt_air(proof_options).with_name(&format!("LT[{}]", i))) as VmAir
            })
            .collect();
        let shifts: Vec<_> = (0..table_counts.shift)
            .map(|i| {
                Box::new(create_shift_air(proof_options).with_name(&format!("SHIFT[{}]", i)))
                    as VmAir
            })
            .collect();
        let decode: VmAir = {
            // The instruction map, decoded once here rather than on every call:
            // only the multilinear verifier asks, but it asks per proof. The
            // verifier hands it in decoded, its columns built once
            // ([`BlockAirInputs::decoded`]), so an undecodable word is its
            // error, never this panic.
            type Columns = Arc<dyn Fn() -> Vec<Vec<FieldElement<F>>> + Send + Sync>;
            let columns: Columns = match decoded {
                Some(decoded) => Arc::new(move || decoded.columns()),
                None => {
                    let instructions = decode::instructions_from_elf(elf)
                        .expect("the ELF decodes into instructions");
                    Arc::new(move || decode::preprocessed_columns(&instructions))
                }
            };
            Box::new(
                create_decode_air(proof_options)
                    .with_preprocessed_columns(decode::NUM_PRECOMPUTED_COLS, columns),
            )
        };
        let muls: Vec<_> = (0..table_counts.mul)
            .map(|i| {
                Box::new(create_mul_air(proof_options).with_name(&format!("MUL[{}]", i))) as VmAir
            })
            .collect();
        let dvrms: Vec<_> = (0..table_counts.dvrm)
            .map(|i| {
                Box::new(create_dvrm_air(proof_options).with_name(&format!("DVRM[{}]", i))) as VmAir
            })
            .collect();
        let branches: Vec<_> = (0..table_counts.branch)
            .map(|i| {
                Box::new(create_branch_air(proof_options).with_name(&format!("BRANCH[{}]", i)))
                    as VmAir
            })
            .collect();
        let halt: VmAir = Box::new(create_halt_air(proof_options).with_name("HALT"));
        // A test's shifted HALT ([`SHIFTED_HALT_FOR_TEST`]).
        #[cfg(test)]
        let halt: VmAir = if SHIFTED_HALT_FOR_TEST.with(|c| c.get()) {
            Box::new(crate::table_airs::create_shifted_halt_air(proof_options).with_name("HALT"))
        } else {
            halt
        };
        // KECCAK's and COPY's counts are KECCAK_W's and COPY_W's tables.
        let copies: Vec<_> = (0..table_counts.copy)
            .map(|i| {
                Box::new(
                    crate::table_airs::create_copy_w_air(proof_options)
                        .with_name(&format!("{}[{i}]", crate::tables::copy_w::NAME)),
                ) as VmAir
            })
            .collect();
        let keccaks: Vec<_> = (0..table_counts.keccak)
            .map(|i| {
                Box::new(
                    crate::table_airs::create_keccak_w_air(proof_options)
                        .with_name(&format!("{}[{i}]", crate::tables::keccak_w::NAME)),
                ) as VmAir
            })
            .collect();
        let keccak_rnds: Vec<_> = (0..table_counts.keccak_rnd)
            .map(|i| {
                Box::new(
                    create_keccak_rnd_air(proof_options).with_name(&format!("KECCAK_RND[{i}]")),
                ) as VmAir
            })
            .collect();
        // The columns, not just the commitment: the multilinear path checks the
        // precomputed columns' claimed openings rather than comparing a root, so
        // without the generator it cannot tell a real preprocessed table from a
        // forged one. The univariate path ignores the extra argument.
        let keccak_rc: VmAir = Box::new(
            create_keccak_rc_air(proof_options).with_preprocessed_columns(
                tables::keccak_rc::NUM_PRECOMPUTED_COLS,
                Arc::new(tables::keccak_rc::preprocessed_columns),
            ),
        );
        let ecdases: Vec<_> = (0..table_counts.ecdas)
            .map(|i| {
                Box::new(create_ecdas_air(proof_options).with_name(&format!("ECDAS[{i}]"))) as VmAir
            })
            .collect();
        // ECREC's tables are ECREC_W's (the word format's): the count is
        // ECREC's, the name and the AIR ECREC_W's.
        let ecrecs: Vec<_> = (0..table_counts.ecrec)
            .map(|i| {
                Box::new(
                    crate::table_airs::create_ecrec_w_air(proof_options)
                        .with_name(&format!("{}[{i}]", crate::tables::ecrec_w::NAME)),
                ) as VmAir
            })
            .collect();
        // ⚠ THE COLUMNS, NOT ONLY THE COMMITMENT. `with_preprocessed` alone
        // leaves `precomputed_columns()` empty, and the multilinear verifier
        // checks exactly that list — an empty one in zero iterations. INIT and
        // FINI (the epoch's `R_i` and `R_{i+1}`, or a monolithic proof's entry
        // file and halted file) bind only through the columns on that path.
        let RegisterPreprocessed { init, fini } = register_preprocessed;
        let (init, fini) = (init.to_vec(), fini.to_vec());
        // Named "REGISTER" whatever `final_pc_ts` is, as CPU tables are named by
        // position: the block's routes, stream names and families read the name.
        let register: VmAir = Box::new(
            create_register_air(proof_options, final_pc_ts)
                .with_name("REGISTER")
                .with_preprocessed_columns(
                    register::inrow::NUM_PREPROCESSED_COLS,
                    Arc::new(move || register::inrow::preprocessed_columns(&init, &fini)),
                ),
        );
        // MEMW_R's slots hold the residual register tables (the same names and
        // counts: the block's routes and its statement read them).
        let memw_registers: Vec<_> = (0..table_counts.memw_register)
            .map(|i| {
                Box::new(
                    create_register_residual_air(proof_options).with_name(&format!("MEMW_R[{i}]")),
                ) as VmAir
            })
            .collect();
        let eqs: Vec<_> = (0..table_counts.eq)
            .map(|i| {
                Box::new(create_eq_air(proof_options).with_name(&format!("EQ[{}]", i))) as VmAir
            })
            .collect();
        let bytewises: Vec<_> = (0..table_counts.bytewise)
            .map(|i| {
                Box::new(create_bytewise_air(proof_options).with_name(&format!("BYTEWISE[{}]", i)))
                    as VmAir
            })
            .collect();
        let cpu32s: Vec<_> = (0..table_counts.cpu32)
            .map(|i| {
                Box::new(create_cpu32_air(proof_options).with_name(&format!("CPU32[{}]", i)))
                    as VmAir
            })
            .collect();

        #[cfg(feature = "debug-checks")]
        debug_report::print_bus_legend();

        Self {
            cpus,
            bitwise,
            lts,
            shifts,
            decode,
            muls,
            dvrms,
            branches,
            halt,
            copies,
            keccaks,
            keccak_rnds,
            keccak_rc,
            ecdases,
            ecrecs,
            register,
            pages: Vec::new(),
            memw_registers,
            include_halt,
            eqs,
            bytewises,
            cpu32s,
            local_bytes: Vec::new(),
            word_tables: std::array::from_fn(|_| Vec::new()),
            call_tables: Vec::new(),
        }
    }

    /// The call tables `tables` states (the verifier's reading of a statement,
    /// [`call_tables::call_tables_of`]: kinds in increasing order of id),
    /// each kind's tables named `<NAME>[i]`, after CPU32's in
    /// [`Self::air_refs`] order. Refuses a kind whose table has not landed in
    /// this build, which the reading has already refused, and a kind's AIR
    /// not named `<NAME>[i]`: the per-kind checks find a kind's tables by
    /// that name.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn with_call_tables(
        &mut self,
        opts: &ProofOptions,
        tables: &[(call_tables::CallTable, usize)],
    ) -> Result<(), Error> {
        let mut airs = Vec::new();
        for &(kind, count) in tables {
            for i in 0..count {
                let air = call_tables::call_table_air(kind, i, opts)?;
                let want = format!("{}[{i}]", kind.name());
                if air.name() != want {
                    return Err(Error::InvalidTableCounts(format!(
                        "the {} table {i} is named {}, not {want}",
                        kind.name(),
                        air.name()
                    )));
                }
                airs.push(air);
            }
        }
        self.call_tables = airs;
        Ok(())
    }

    /// The block format's `count` LOCAL_BYTES tables, named `LOCAL_BYTES[j]`,
    /// after every other table in [`Self::air_refs`] order.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn with_local_bytes(&mut self, opts: &ProofOptions, count: usize) {
        #[cfg(test)]
        LOCAL_BYTES_AIRS_BUILT.with(|built| built.set(built.get() + count));
        self.local_bytes = (0..count)
            .map(|j| {
                // A test's LOCAL_BYTES of another definition
                // ([`LOCAL_BYTES_INTERACTIONS_FOR_TEST`]).
                #[cfg(test)]
                if let Some(interactions) =
                    LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| c.borrow().clone())
                {
                    return Box::new(
                        crate::table_airs::create_local_bytes_air_with(opts, interactions)
                            .with_name(&format!("LOCAL_BYTES[{j}]")),
                    ) as VmAir;
                }
                Box::new(
                    crate::table_airs::create_local_bytes_air(opts)
                        .with_name(&format!("LOCAL_BYTES[{j}]")),
                ) as VmAir
            })
            .collect();
    }

    /// This set's memory tables: a PAGE_W table a page of `page_configs` (the
    /// block's pages, in order), and `counts[k]` tables of each word family
    /// `k` ([`crate::tables::word_cpu::WORD_TABLES`]: the CPU's six by the
    /// words an access touches, then MEMW_W), named `<family>[i]`, right after
    /// BYTEWISE's. Refuses a page PAGE_W cannot hold (a base that is not
    /// page-aligned).
    #[cfg(test)]
    pub(crate) fn with_word_memory(
        &mut self,
        opts: &ProofOptions,
        counts: [usize; 7],
        page_configs: &[crate::tables::page::PageConfig],
    ) -> Result<(), Error> {
        self.with_word_memory_at(opts, counts, page_configs, 0)
    }

    /// [`Self::with_word_memory`] with the pages in page tables of runs of at
    /// most `2^page_run_log2` pages ([`crate::tables::page_w::page_tables`]),
    /// in the tables' order: one PAGE_W table a page at 0. Refuses a page list
    /// or a run the rule refuses.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn with_word_memory_at(
        &mut self,
        opts: &ProofOptions,
        counts: [usize; 7],
        page_configs: &[crate::tables::page::PageConfig],
        page_run_log2: u8,
    ) -> Result<(), Error> {
        let tables = crate::tables::page_w::page_tables(page_configs, page_run_log2)
            .map_err(Error::Prover)?;
        #[cfg(test)]
        PAGE_AIRS_BUILT.with(|built| built.set(built.get() + tables.len()));
        self.pages = tables
            .iter()
            .map(|table| crate::table_airs::create_page_table_air(opts, table, page_configs))
            .collect::<Result<_, _>>()
            .map_err(Error::Prover)?;
        let mut word_tables: [Vec<VmAir>; 7] = std::array::from_fn(|_| Vec::new());
        for ((family, &count), tables) in crate::tables::word_cpu::WORD_TABLES
            .iter()
            .zip(&counts)
            .zip(word_tables.iter_mut())
        {
            for i in 0..count {
                let name = format!("{family}[{i}]");
                let air: VmAir = match *family {
                    "MEM_LOAD8" => {
                        Box::new(crate::table_airs::create_mem_load8_air(opts).with_name(&name))
                    }
                    "MEM_STORE8" => {
                        Box::new(crate::table_airs::create_mem_store8_air(opts).with_name(&name))
                    }
                    "MEM_LOADW" => {
                        Box::new(crate::table_airs::create_mem_loadw_air(opts).with_name(&name))
                    }
                    "MEM_STOREW" => {
                        Box::new(crate::table_airs::create_mem_storew_air(opts).with_name(&name))
                    }
                    "MEM_LOAD2W" => {
                        Box::new(crate::table_airs::create_mem_load2w_air(opts).with_name(&name))
                    }
                    "MEM_STORE2W" => {
                        Box::new(crate::table_airs::create_mem_store2w_air(opts).with_name(&name))
                    }
                    _ => Box::new(crate::table_airs::create_memw_w_air(opts).with_name(&name)),
                };
                tables.push(air);
            }
        }
        self.word_tables = word_tables;
        Ok(())
    }
}

// =============================================================================
// Bus Balance Target: Verifier-Computed COMMIT Output Bus
// =============================================================================

/// Compute the bus balance offset for the COMMIT[index, value] bus.
///
/// The COPY chip commits eight bytes per row but sends them as eight
/// `(index, value)` pairs, one per byte, so this rebuild is independent of the
/// prover's row schedule — which it has to be: the schedule restarts at every
/// commit ECALL and the verifier sees only the concatenated `public_output`.
///
/// For each public output byte at index `i` with value `v`:
///   `fingerprint = z - (BusId::Commit * α^0 + i * α^1 + v * α^2)`
///   `term = +1 / fingerprint`
///
/// Returns `Some(Σ term)` — the positive receiver contribution that is no
/// longer present as an in-trace table. For empty public output, returns
/// `Some(zero)`. Returns `None` on a fingerprint collision (zero divisor),
/// which the caller should treat as verification failure.
pub(crate) fn compute_commit_bus_offset(
    public_output: &[u8],
    start_index: u64,
    z: &FieldElement<E>,
    alpha: &FieldElement<E>,
) -> Option<FieldElement<E>> {
    if public_output.is_empty() {
        return Some(FieldElement::zero());
    }

    let bus_id = FieldElement::<E>::from(BusId::Commit as u64);
    let alpha_sq = alpha * alpha;

    // fingerprint_i = z - (BusId::Commit + (start_index + i)·α + value_i·α²).
    // `start_index` is the carried x254: 0 for a monolithic proof or the first
    // epoch, nonzero for a continuation epoch whose commits continue a prior one.
    let mut fingerprints: Vec<FieldElement<E>> = public_output
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let global_index = start_index + i as u64;
            let linear_combination = bus_id
                + (FieldElement::<E>::from(global_index) * alpha)
                + (FieldElement::<E>::from(value as u64) * alpha_sq);
            z - linear_combination
        })
        .collect();

    // Batch inversion: 1 inversion + O(3N) muls instead of N field inversions.
    // `Err` iff some fingerprint is zero (a collision) — treat as failure.
    FieldElement::inplace_batch_inverse(&mut fingerprints).ok()?;

    Some(
        fingerprints
            .iter()
            .fold(FieldElement::<E>::zero(), |acc, term| acc + term),
    )
}
