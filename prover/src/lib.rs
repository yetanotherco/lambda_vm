//! Proves execution of RISC-V ELF programs with a BLAKE3 WHIR base
//! and recursion levels.

#[cfg(all(target_arch = "riscv64", feature = "test-faults"))]
compile_error!("the RISC-V verifier cannot be built with test-faults");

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
            Error::Prover(msg) | Error::ClusterTransport(msg) => write!(f, "proving error: {msg}"),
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

/// Sub-proof index of the first CPU table: [`VmAirs::air_refs`] puts the four
/// fixed tables (BITWISE, DECODE, KECCAK_RC, REGISTER), HALT (when included),
/// the counted COPY, KECCAK, KECCAK_RND, ECDAS and ECREC tables first.
fn cpu_start(include_halt: bool, counted: [usize; 5]) -> usize {
    4 + usize::from(include_halt) + counted.iter().sum::<usize>()
}

/// [`cpu_start`] for a proof's declared `table_counts`.
pub(crate) fn cpu_proof_start(include_halt: bool, table_counts: &TableCounts) -> usize {
    cpu_start(
        include_halt,
        [
            table_counts.copy,
            table_counts.keccak,
            table_counts.keccak_rnd,
            table_counts.ecdas,
            table_counts.ecrec,
        ],
    )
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

impl BlockAirInputs {
    pub(crate) fn new(
        _opts: &ProofOptions,
        program: &Elf,
        cpu_heights: Vec<usize>,
        public_output: &[u8],
    ) -> Result<Self, Error> {
        crate::tables::cpu::validate_heights(&cpu_heights)?;
        // The executor's cap on the committed bytes: a longer output has no
        // execution, so no statement may claim one.
        if public_output.len() as u64 > executor::vm::memory::MAX_PUBLIC_OUTPUT_TOTAL_SIZE {
            return Err(Error::InvalidTableCounts(format!(
                "the public output is {} bytes, past the executor's cap of {}",
                public_output.len(),
                executor::vm::memory::MAX_PUBLIC_OUTPUT_TOTAL_SIZE
            )));
        }
        let committed = u32::try_from(public_output.len()).map_err(|_| {
            Error::InvalidTableCounts("the public output exceeds u32 range".to_string())
        })?;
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

/// Prover-only fast path for [`block_airs`]: builds the exact same [`VmAirs`]
/// set without constructing and discarding full `KECCAK_RND`, `ECDAS`, or
/// un-kept `BITWISE` AIRs, and constructs independent AIR families in parallel.
pub(crate) fn prover_block_airs(
    program: &Elf,
    opts: &ProofOptions,
    table_counts: &TableCounts,
    inputs: &BlockAirInputs,
    keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm,
    ecdas: crate::tables::ecdas::EcdasForm,
) -> VmAirs {
    #[cfg(not(feature = "parallel"))]
    {
        block_airs(program, opts, table_counts, inputs, keccak_rnd, ecdas)
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let cpu_heights = &inputs.cpu_heights;
        assert_eq!(
            cpu_heights.len(),
            table_counts.cpu,
            "one height per CPU table"
        );
        let ts_bases = tables::cpu::timestamp_bases(cpu_heights);
        let total_cpu_rows: u64 = cpu_heights.iter().map(|&h| h as u64).sum();
        let final_pc_ts = tables::cpu::final_pc_timestamp(total_cpu_rows + inputs.cpu_start as u64);
        let RegisterPreprocessed { init, fini } = inputs.register.preprocessed();
        let (init, fini) = (init.to_vec(), fini.to_vec());

        // Build heavy families and singletons in parallel across the rayon pool.
        let ((cpus, keccak_rnds, ecdases, rest_a), rest_b) = rayon::join(
            || {
                let (cpus, (keccak_rnds, ecdases, rest_a)) = rayon::join(
                    || -> Vec<VmAir> {
                        (0..cpu_heights.len())
                            .into_par_iter()
                            .map(|i| {
                                let height = cpu_heights[i];
                                let ts_base = ts_bases[i];
                                Box::new(
                                    create_cpu_air(
                                        opts,
                                        ts_base
                                            + tables::cpu::TIMESTAMP_STRIDE
                                                * inputs.cpu_start as u64,
                                    )
                                    .with_name(&format!("CPU[{i}]"))
                                    .with_preprocessed_columns(
                                        tables::cpu::NUM_PRECOMPUTED_COLS,
                                        Arc::new(move || {
                                            vec![tables::cpu::timestamp_column(height)]
                                        }),
                                    ),
                                ) as VmAir
                            })
                            .collect()
                    },
                    || {
                        let (keccak_rnds, (ecdases, rest_a)) = rayon::join(
                            || -> Vec<VmAir> {
                                (0..table_counts.keccak_rnd)
                                    .into_par_iter()
                                    .map(|i| {
                                        let air = if keccak_rnd
                                            != crate::tables::keccak_rnd::KeccakRndForm::Full
                                        {
                                            crate::table_airs::create_keccak_rnd_air_for(
                                                opts, keccak_rnd,
                                            )
                                        } else {
                                            create_keccak_rnd_air(opts)
                                        };
                                        Box::new(air.with_name(&format!("KECCAK_RND[{i}]")))
                                            as VmAir
                                    })
                                    .collect()
                            },
                            || {
                                rayon::join(
                                    || -> Vec<VmAir> {
                                        (0..table_counts.ecdas)
                                            .into_par_iter()
                                            .map(|i| {
                                                if ecdas != crate::tables::ecdas::EcdasForm::Bytes {
                                                    crate::table_airs::create_ecdas_air_for(
                                                        opts,
                                                        ecdas,
                                                        &format!("ECDAS[{i}]"),
                                                    )
                                                } else {
                                                    Box::new(
                                                        create_ecdas_air(opts)
                                                            .with_name(&format!("ECDAS[{i}]")),
                                                    )
                                                        as VmAir
                                                }
                                            })
                                            .collect()
                                    },
                                    || {
                                        let ecrecs: Vec<VmAir> = (0..table_counts.ecrec)
                                            .into_par_iter()
                                            .map(|i| {
                                                Box::new(
                                                    crate::table_airs::create_ecrec_w_air(opts)
                                                        .with_name(&format!(
                                                            "{}[{i}]",
                                                            crate::tables::ecrec_w::NAME
                                                        )),
                                                )
                                                    as VmAir
                                            })
                                            .collect();
                                        let keccaks: Vec<VmAir> = (0..table_counts.keccak)
                                            .into_par_iter()
                                            .map(|i| {
                                                Box::new(
                                                    crate::table_airs::create_keccak_w_air(opts)
                                                        .with_name(&format!(
                                                            "{}[{i}]",
                                                            crate::tables::keccak_w::NAME
                                                        )),
                                                )
                                                    as VmAir
                                            })
                                            .collect();
                                        let copies: Vec<VmAir> = (0..table_counts.copy)
                                            .into_par_iter()
                                            .map(|i| {
                                                Box::new(
                                                    crate::table_airs::create_copy_w_air(opts)
                                                        .with_name(&format!(
                                                            "{}[{i}]",
                                                            crate::tables::copy_w::NAME
                                                        )),
                                                )
                                                    as VmAir
                                            })
                                            .collect();
                                        (ecrecs, keccaks, copies)
                                    },
                                )
                            },
                        );
                        (keccak_rnds, ecdases, rest_a)
                    },
                );
                (cpus, keccak_rnds, ecdases, rest_a)
            },
            || {
                let (part1, part2) = rayon::join(
                    || {
                        let bitwise: VmAir = if inputs.kept_bitwise {
                            Box::new(create_bitwise_air(opts).with_preprocessed_columns(
                                bitwise::NUM_PRECOMPUTED_COLS,
                                Arc::new(bitwise::kept_preprocessed_columns),
                            ))
                        } else {
                            Box::new(create_bitwise_air(opts).with_preprocessed_columns(
                                bitwise::NUM_PRECOMPUTED_COLS,
                                Arc::new(bitwise::preprocessed_columns),
                            ))
                        };
                        let decode: VmAir = {
                            type Columns = Arc<dyn Fn() -> Vec<Vec<FieldElement<F>>> + Send + Sync>;
                            let columns: Columns = match inputs.decoded.clone() {
                                Some(decoded) => Arc::new(move || decoded.columns()),
                                None => {
                                    let instructions = decode::instructions_from_elf(program)
                                        .expect("the ELF decodes into instructions");
                                    Arc::new(move || decode::preprocessed_columns(&instructions))
                                }
                            };
                            Box::new(
                                create_decode_air(opts).with_preprocessed_columns(
                                    decode::NUM_PRECOMPUTED_COLS,
                                    columns,
                                ),
                            )
                        };
                        let keccak_rc: VmAir =
                            Box::new(create_keccak_rc_air(opts).with_preprocessed_columns(
                                tables::keccak_rc::NUM_PRECOMPUTED_COLS,
                                Arc::new(tables::keccak_rc::preprocessed_columns),
                            ));
                        let register: VmAir = Box::new(
                            create_register_air(opts, final_pc_ts)
                                .with_name("REGISTER")
                                .with_preprocessed_columns(
                                    register::inrow::NUM_PREPROCESSED_COLS,
                                    Arc::new(move || {
                                        register::inrow::preprocessed_columns(&init, &fini)
                                    }),
                                ),
                        );
                        let halt: VmAir = Box::new(create_halt_air(opts).with_name("HALT"));
                        (bitwise, decode, keccak_rc, register, halt)
                    },
                    || {
                        let lts: Vec<VmAir> = (0..table_counts.lt)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(create_lt_air(opts).with_name(&format!("LT[{i}]")))
                                    as VmAir
                            })
                            .collect();
                        let shifts: Vec<VmAir> = (0..table_counts.shift)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(create_shift_air(opts).with_name(&format!("SHIFT[{i}]")))
                                    as VmAir
                            })
                            .collect();
                        let muls: Vec<VmAir> = (0..table_counts.mul)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(create_mul_air(opts).with_name(&format!("MUL[{i}]")))
                                    as VmAir
                            })
                            .collect();
                        let dvrms: Vec<VmAir> = (0..table_counts.dvrm)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(create_dvrm_air(opts).with_name(&format!("DVRM[{i}]")))
                                    as VmAir
                            })
                            .collect();
                        let branches: Vec<VmAir> = (0..table_counts.branch)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(create_branch_air(opts).with_name(&format!("BRANCH[{i}]")))
                                    as VmAir
                            })
                            .collect();
                        let memw_registers: Vec<VmAir> = (0..table_counts.memw_register)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(
                                    create_register_residual_air(opts)
                                        .with_name(&format!("MEMW_R[{i}]")),
                                ) as VmAir
                            })
                            .collect();
                        let eqs: Vec<VmAir> = (0..table_counts.eq)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(create_eq_air(opts).with_name(&format!("EQ[{i}]")))
                                    as VmAir
                            })
                            .collect();
                        let bytewises: Vec<VmAir> = (0..table_counts.bytewise)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(
                                    create_bytewise_air(opts).with_name(&format!("BYTEWISE[{i}]")),
                                ) as VmAir
                            })
                            .collect();
                        let cpu32s: Vec<VmAir> = (0..table_counts.cpu32)
                            .into_par_iter()
                            .map(|i| {
                                Box::new(create_cpu32_air(opts).with_name(&format!("CPU32[{i}]")))
                                    as VmAir
                            })
                            .collect();
                        (
                            lts,
                            shifts,
                            muls,
                            dvrms,
                            branches,
                            memw_registers,
                            eqs,
                            bytewises,
                            cpu32s,
                        )
                    },
                );
                (part1, part2)
            },
        );
        let (ecrecs, keccaks, copies) = rest_a;
        let (
            (bitwise, decode, keccak_rc, register, halt),
            (lts, shifts, muls, dvrms, branches, memw_registers, eqs, bytewises, cpu32s),
        ) = rest_b;

        #[cfg(feature = "debug-checks")]
        debug_report::print_bus_legend();

        VmAirs {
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
            include_halt: true,
            eqs,
            bytewises,
            cpu32s,
            local_bytes: Vec::new(),
            word_tables: std::array::from_fn(|_| Vec::new()),
            call_tables: Vec::new(),
        }
    }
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
        let mut refs: Vec<&dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>> = vec![
            self.bitwise.as_ref(),
            self.decode.as_ref(),
            self.keccak_rc.as_ref(),
            self.register.as_ref(),
        ];
        if self.include_halt {
            refs.push(self.halt.as_ref());
        }
        for air in &self.copies {
            refs.push(air.as_ref());
        }
        for air in &self.keccaks {
            refs.push(air.as_ref());
        }
        for air in &self.keccak_rnds {
            refs.push(air.as_ref());
        }
        for air in &self.ecdases {
            refs.push(air.as_ref());
        }
        for air in &self.ecrecs {
            refs.push(air.as_ref());
        }
        debug_assert_eq!(
            refs.len(),
            cpu_start(
                self.include_halt,
                [
                    self.copies.len(),
                    self.keccaks.len(),
                    self.keccak_rnds.len(),
                    self.ecdases.len(),
                    self.ecrecs.len(),
                ],
            ),
            "cpu_proof_start must match the air_refs layout"
        );
        for air in &self.cpus {
            refs.push(air.as_ref());
        }
        for air in &self.lts {
            refs.push(air.as_ref());
        }
        for air in &self.shifts {
            refs.push(air.as_ref());
        }
        for air in &self.muls {
            refs.push(air.as_ref());
        }
        for air in &self.dvrms {
            refs.push(air.as_ref());
        }
        for air in &self.branches {
            refs.push(air.as_ref());
        }
        for air in &self.pages {
            refs.push(air.as_ref());
        }
        for air in &self.memw_registers {
            refs.push(air.as_ref());
        }
        for air in &self.eqs {
            refs.push(air.as_ref());
        }
        for air in &self.bytewises {
            refs.push(air.as_ref());
        }
        for air in self.word_tables.iter().flatten() {
            refs.push(air.as_ref());
        }
        for air in &self.cpu32s {
            refs.push(air.as_ref());
        }
        for air in &self.call_tables {
            refs.push(air.as_ref());
        }
        for air in &self.local_bytes {
            refs.push(air.as_ref());
        }

        refs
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
