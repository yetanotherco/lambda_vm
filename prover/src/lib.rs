//! STARK prover for the Lambda VM.
//!
//! Proves correct execution of RISC-V ELF binaries by generating
//! multi-table STARK proofs (CPU, bitwise, LT, memory, load).
//!
//! # Example
//! ```ignore
//! let elf_bytes = std::fs::read("program.elf").unwrap();
//! let vm_proof = lambda_vm_prover::prove(&elf_bytes).unwrap();
//! assert!(lambda_vm_prover::verify(&vm_proof, &elf_bytes).unwrap());
//! ```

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
pub mod constraints;
pub mod continuation;
#[cfg(feature = "debug-checks")]
mod debug_report;
pub mod hash_pin;
#[cfg(feature = "instruments")]
pub mod instruments;
pub mod lfm;
pub mod multilinear_prove;
mod paged_mem;
pub use stark::profile_markers;
pub mod recursion;
pub mod security_posture;
mod statement;
pub mod tables;
pub mod test_utils;
#[cfg(test)]
pub mod tests;
pub mod whir_hash_knob;
pub mod whir_identity;
pub mod zf_format;

// Exercise the real runner with the lib-test proof posture and allocator on
// the host. The separately built runner always uses the production posture.
#[cfg(all(
    test,
    feature = "parallel",
    feature = "test-security",
    not(feature = "cuda")
))]
extern crate self as lambda_vm_prover;
#[cfg(all(
    test,
    feature = "parallel",
    feature = "test-security",
    not(feature = "cuda")
))]
#[path = "bin/cluster.rs"]
#[allow(dead_code)]
mod cluster_stage_runner;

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

use crypto::fiat_shamir::is_transcript::IsTranscript;
use executor::elf::Elf;
use executor::vm::execution::Executor;
use math::field::element::FieldElement;
use stark::prover::IsStarkProver;
use stark::traits::AIR;
use stark::verifier::IsStarkVerifier;

use crate::statement::{StatementKind, absorb_statement, absorb_statement_with_digest};
pub use crate::tables::MaxRowsConfig;
use crate::tables::bitwise;
use crate::tables::decode;
use crate::tables::page;
use crate::tables::register;
use crate::tables::trace_builder::Traces;
use crate::tables::types::BusId;
use crate::test_utils::{
    E, F, VmAir, create_bitwise_air, create_blake3_air, create_branch_air, create_bytewise_air,
    create_copy_air, create_cpu_air, create_cpu32_air, create_decode_air, create_dvrm_air,
    create_ecdas_air, create_ecrec_air, create_ecsm_air, create_eq_air, create_halt_air,
    create_hint_air, create_is_wh_air, create_keccak_air, create_keccak_rc_air,
    create_keccak_rnd_air, create_load_air, create_lt_air, create_memw_air,
    create_memw_aligned_air, create_memw_register_air, create_mul_air, create_page_air,
    create_register_air, create_shift_air, create_store_air,
};

#[cfg(test)]
thread_local! {
    /// The PAGE AIRs [`VmAirs::new`] built on this thread, one a listed page:
    /// a test reads it around a frame.
    pub(crate) static PAGE_AIRS_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Re-exported for downstream hosts and verifier guests (e.g. the in-VM
// recursion guest): `Commitment` is carried in the guest's private input
// (see `GuestInput`); the proof-options types name the parameters
// fixed at guest build time (`recursion::Preset`).
pub use stark::config::Commitment;
pub use stark::proof::options::{GoldilocksCubicProofOptions, ProofOptions};
use stark::proof::stark::MultiProof;
use stark::proof::view::{MultiProofView, ProofViewSource};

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
/// out of a table carrying 0.035% of the epoch's own cells. It left this count
/// for [`TableCounts::blake3`], and the six accelerator chips followed it for
/// the same reason — see that field for why omitting such a table is sound
/// (`thoughts/shared/block-compression/WRAP-GROWTH-BISECT.md`).
pub const FIXED_TABLE_COUNT: usize = 5;

/// How many sub-proofs each counted table contributes. Chunked chips report
/// their chunk count; the six accelerators and IS_WH are not chunked and report
/// 0 or 1 (see `validate`). The verifier needs this to reconstruct matching AIRs.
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
    /// ★ BLAKE3 tables: **0 or 1**, not a chunk count — 1 iff the workload
    /// executed at least one BLAKE3 syscall.
    ///
    /// ## Why a zero here is sound, when a zero anywhere else is not
    ///
    /// Every other field in this struct is rejected at zero by
    /// [`TableCounts::validate`], because dropping (say) the LT table would
    /// delete its constraints while the CPU rows that depend on them stay in
    /// the proof — the classic remove-the-checker forgery. BLAKE3 is different,
    /// and the difference is a bus argument, not a convention:
    ///
    /// - CPU is the sole SENDER on [`tables::types::BusId::Ecall`], with
    ///   multiplicity `Column(cols::ECALL)` and tuple
    ///   `[timestamp, 0, rv1]`, where `rv1` is the syscall number read out of
    ///   the guest's register — **trace data**, not a constant
    ///   (`tables/cpu.rs`, the ECALL sender).
    /// - Each syscall table RECEIVES on that same bus with its own syscall
    ///   number as a hardcoded constant in the tuple. The BLAKE3 table has TWO
    ///   such receivers, one per mode: the single-compression receive carries
    ///   `BLAKE3_SYSCALL_NUMBER` (`tables/blake3.rs`, interaction 1) and the
    ///   absorb receive carries `BLAKE3_ABSORB_SYSCALL_NUMBER` (gated on the
    ///   group's FIRST row). No other receiver in the machine carries either
    ///   constant, so the argument covers both syscalls: omitting the table
    ///   strands compress sends and absorb sends alike.
    ///
    /// So a workload that executes a BLAKE3 syscall — either mode — necessarily
    /// puts a send on the Ecall bus whose tuple only the BLAKE3 table can match. Omit the
    /// table and that send has no receiver: the global LogUp sum is non-zero,
    /// and `multi_verify` rejects on bus balance before any constraint is
    /// evaluated. A prover claiming `blake3: 0` for an epoch that used BLAKE3
    /// is therefore not saving work — it is producing a proof that cannot
    /// verify. The count is a size hint the bus already enforces, not a
    /// permission the verifier grants.
    ///
    /// ## Why it must still be bound into the statement
    ///
    /// `include_halt` is NOT a precedent for leaving this unbound: `is_final`
    /// is known to the verifier a priori, whereas "this epoch used BLAKE3" is
    /// asserted by the prover. Unbound, prover and verifier could build
    /// different AIR sets from the same bytes. It is bound the same way every
    /// other count is — absorbed into the Fiat-Shamir transcript by
    /// `statement::absorb_statement_with_digest`, so a disagreement diverges
    /// every derived challenge — and cross-checked against the sub-proof count
    /// in `verify_proof_parts`.
    ///
    /// Bounded above by 1 in [`TableCounts::validate`]: extra BLAKE3 tables buy
    /// an attacker nothing, but an unbounded count would let a malformed proof
    /// make the verifier build arbitrarily many AIRs before any other check.
    pub blake3: usize,
    /// IS_WH: the range check for the top 48 bits of the `DWordWHH` addresses
    /// a chip sends it (today only KECCAK's state address). One table when any
    /// is sent, none otherwise; at most one ([`TableCounts::validate`]), which is
    /// what bounds its multiplicity sum. Zero is sound by the same bus argument
    /// as COPY's: KECCAK's `IS_WH` sends have no other receiver.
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
    /// summed over the tables that are present — rejects the proof. For BLAKE3
    /// the same argument is spelled out end to end on [`TableCounts::blake3`],
    /// down to the two Ecall receivers that make it airtight.
    ///
    /// Two things that argument needs, both pinned by tests. Each omitted table
    /// must be a bus participant (`every_table_participates_in_the_bus`), and
    /// the term left unmatched must sit on a bus whose other participants all
    /// have constrained multiplicities — a term whose counterparty is a free
    /// witness, like every range check received by BITWISE, can be cancelled by
    /// lowering that witness (`no_present_table_contributes_zero_to_the_bus`
    /// carries the argument).
    ///
    /// MEMW and MEMW_A are the exception to read carefully: they post the same
    /// receiver on the same bus and the split between them is a host-side
    /// routing decision, so `memw_aligned = 0` with everything routed through
    /// MEMW balances and is an honest, wider proof. What keeps that trio sound
    /// is constraint equivalence, not this count.
    pub fn validate(&self) -> Result<(), Error> {
        let required = [("cpu", self.cpu), ("memw_register", self.memw_register)];
        for (name, count) in required {
            if count == 0 {
                return Err(Error::InvalidTableCounts(format!(
                    "{name} count is 0 — required table must have at least 1 chunk"
                )));
            }
        }
        // The accelerators and IS_WH are not chunked: `generate_optional` emits
        // one table or none, so a count above 1 is a shape no prover can produce.
        // The sub-proof cross-check constrains only the *total*, so on its own it
        // lets an inflated count through whenever another count is
        // lowered to match; this pins the per-field shape instead. It is not
        // load-bearing for memory safety — both verifiers run the cross-check
        // before any count sizes an AIR set — and if one of them ever becomes
        // chunked, this list is what changes. IS_WH is the exception, see its
        // entry: for it the bound is soundness, not shape.
        //
        // BLAKE3 belongs to the same list for the same reason, and had its own
        // bound before these six existed: nothing is gained by claiming more
        // than one BLAKE3 table, and an unbounded count would have the verifier
        // allocate AIRs off a number the proof has not been checked against.
        let at_most_one = [
            ("keccak", self.keccak),
            ("keccak_rnd", self.keccak_rnd),
            ("ecsm", self.ecsm),
            ("ecdas", self.ecdas),
            ("hint", self.hint),
            ("ecrec", self.ecrec),
            ("copy", self.copy),
            ("blake3", self.blake3),
            // Load-bearing for soundness: this is what bounds the IS_WH
            // multiplicity sum per proof. One table of at most 2^k rows, each
            // μ < 2^20, stays far below p, so no stack of repeated rows reaches
            // μ = −1 (spec verifier.typ TODO). Chunking IS_WH needs a bound on
            // its total row count in place of this one.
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

/// A complete VM proof bundle containing the STARK proof and metadata
/// needed by the verifier to reconstruct the AIR configuration.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct VmProof {
    /// The multi-table STARK proof.
    pub proof: MultiProof<F, E, ()>,
    /// Run-length encoded runtime page ranges.
    /// These are zero-initialized pages accessed during execution but not
    /// covered by ELF segments (stack, heap, etc.).
    pub runtime_page_ranges: Vec<RuntimePageRange>,
    /// Number of chunks for each split table.
    /// The verifier needs this to reconstruct matching AIRs.
    pub table_counts: TableCounts,
    /// Committed public output bytes.
    pub public_output: Vec<u8>,
    /// Number of PAGE tables that hold private input data.
    /// These pages are NOT preprocessed — the verifier reconstructs them
    /// as non-preprocessed tables starting at `PRIVATE_INPUT_START_INDEX`.
    pub num_private_input_pages: usize,
}

/// The private-input bundle the recursion verifier guest consumes: an inner
/// proof plus the DECODE/ELF-data-page commitments supplied instead of
/// recomputed in-VM (see `bench_vs/lambda/recursion`), and the inner ELF bytes
/// needed to reconstruct the AIRs and (via `statement::program_id_from_elf`)
/// bind the supplied roots to a program identity.
///
/// Archived as one rkyv blob so the guest reads every field straight from the
/// input buffer with no deserialization pass.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct GuestInput {
    pub vm_proof: VmProof,
    pub inner_elf: Vec<u8>,
    pub decode_commitment: Commitment,
    pub page_commitments: Vec<(u64, Commitment)>,
}

// ============================================================================
// Recursion-input wire format: aligning magic prefix + rkyv archive
// ============================================================================
//
// The guest reads the archive in place with naturally-aligned loads (archived
// field elements are 8-aligned; we require 16 for headroom), and the executor
// traps unaligned doubleword loads. The executor maps the private input as
// `[u32 len][payload...]` with the payload at `PRIVATE_INPUT_START + 4`, which
// is only 4-aligned. A fixed prefix pads the payload so the archive that
// follows lands 16-aligned, and doubles as a magic + version tag the guest
// validates before the unsafe access.

/// 4-byte magic identifying a lambda-vm recursion input blob ("LVMR").
pub const RECURSION_INPUT_MAGIC: [u8; 4] = *b"LVMR";

/// Wire-format version of the recursion input blob.
///
/// Any change to a type reachable from `GuestInput` belongs here. The prefix IS
/// checked — `recursion_archive_bytes` rejects a version it does not recognise
/// before the guest's in-place read — so a blob carrying an OLD number is
/// refused legibly. The hazard this constant exists for is the other one: a
/// layout change that does NOT bump it passes that check and is then read in
/// place at offsets the reader does not expect.
///
/// - v1: rkyv 32-bit rel-ptrs.
/// - v2: rkyv pointer_width_64 (64-bit rel-ptrs) — v1 archives are incompatible.
/// - v3: one epoch proof format. `EpochProof::proof` is a `MultiProof` where v2
///   had an `EpochProofBody` enum, so every v2 archive carries a discriminant at
///   an offset a v3 reader does not expect.
/// - v4: `TableCounts` gained the six accelerator fields, which moves every
///   field after it in the archive.
///
/// ⚠ v4 EXISTS BECAUSE TWO BRANCHES BOTH CALLED THEIR CHANGE v3, which is the
/// unbumped case in disguise. The per-table lineage's v3 is the epoch proof
/// format; main's v3 is the accelerator fields. Both are reachable from
/// `GuestInput` and neither is a superset of the other, so two mutually
/// unreadable archives carried one number — and a prefix check cannot tell them
/// apart. Keeping either suffix would have been a silent misread; the merged
/// format carries both changes and is v4.
/// - v5: `TableCounts`' `commit` field became `copy` when COPY absorbed the
///   COMMIT table: the same offset, counting another table.
/// - v6: `TableCounts` gained `is_wh` after `blake3` (main's IS_WH table). Main's
///   own v5 is `is_wh` on a layout with no `copy` or `blake3` field: a different
///   archive, so this one takes a number neither line has used (the v4 lesson).
/// - v7: `TableCounts` gained `ecrec` after `is_wh` (the ECDSA-recovery table).
pub const RECURSION_INPUT_VERSION: u32 = 7;

/// Required alignment (bytes) of the archive's first byte in guest memory.
pub const RECURSION_INPUT_ALIGN: usize = 16;

/// Aligning prefix length: `magic(4) + version(4) + reserved(4) = 12` bytes,
/// chosen so the archive starts 16-aligned given the executor's
/// `PRIVATE_INPUT_START + 4` payload base. Asserted below.
pub const RECURSION_INPUT_PREFIX_LEN: usize = 12;

const _: () = {
    let payload_base = (executor::vm::memory::PRIVATE_INPUT_START_INDEX as usize) + 4;
    let pad =
        (RECURSION_INPUT_ALIGN - (payload_base % RECURSION_INPUT_ALIGN)) % RECURSION_INPUT_ALIGN;
    assert!(
        RECURSION_INPUT_PREFIX_LEN == pad,
        "prefix length must align the archive to RECURSION_INPUT_ALIGN given the private-input payload base",
    );
    assert!(
        (payload_base + RECURSION_INPUT_PREFIX_LEN).is_multiple_of(RECURSION_INPUT_ALIGN),
        "archive must start at a RECURSION_INPUT_ALIGN-aligned guest address",
    );
};

// With no pointer-width feature enabled rkyv silently falls back to 32-bit
// rel-ptrs, capping an archive at ~2 GiB — which large continuation proofs
// exceed, and which nothing else catches: every CI round-trip fits 32-bit
// offsets, and RECURSION_INPUT_VERSION can't flag it since host and guest
// compile the constant from this same file. This compiles into both the host
// and the riscv64 guest graph (the recursion guests path-depend on this
// crate), so a Cargo.toml losing the feature fails the build here.
const _: () = assert!(
    size_of::<rkyv::primitive::ArchivedUsize>() == 8,
    "proof wire format v2 requires rkyv's pointer_width_64 feature on every proof-format crate",
);

/// Encode a [`GuestInput`] into the on-wire blob: a 12-byte
/// `magic + version + reserved` prefix followed by the rkyv archive. The prefix
/// both aligns the archive in guest memory (so in-place reads don't trap) and
/// tags the format/version so the guest can validate before the unsafe access.
pub fn encode_recursion_input(input: &GuestInput) -> Result<Vec<u8>, Error> {
    let archive = rkyv::to_bytes::<rkyv::rancor::Error>(input)
        .map_err(|e| Error::Execution(format!("rkyv encode failed: {e}")))?;
    let mut blob = Vec::with_capacity(RECURSION_INPUT_PREFIX_LEN + archive.len());
    blob.extend_from_slice(&RECURSION_INPUT_MAGIC);
    blob.extend_from_slice(&RECURSION_INPUT_VERSION.to_le_bytes());
    blob.extend_from_slice(&[0u8; 4]); // reserved
    debug_assert_eq!(blob.len(), RECURSION_INPUT_PREFIX_LEN);
    blob.extend_from_slice(&archive);
    Ok(blob)
}

/// Validate the wire prefix and return the archive bytes (zero-copy slice).
/// Returns `None` if the blob is too short or the magic or version doesn't
/// match — callers halt with a legible wrong-format error instead of
/// surfacing whatever bytecheck makes of old-format bytes.
pub fn recursion_archive_bytes(blob: &[u8]) -> Option<&[u8]> {
    if blob.len() < RECURSION_INPUT_PREFIX_LEN {
        return None;
    }
    if blob[0..4] != RECURSION_INPUT_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
    if version != RECURSION_INPUT_VERSION {
        return None;
    }
    Some(&blob[RECURSION_INPUT_PREFIX_LEN..])
}

/// Validate a recursion-input blob's wire prefix and bytecheck-validate its
/// archive, in place. Shared by [`verify_recursion_blob`] and
/// [`crate::recursion::verify_continuation_and_attest`].
///
/// Returns the archived value, the original (possibly-unaligned) archive
/// bytes, and the base pointer `archived` reads from — callers rebasing
/// zero-copy subslices back onto `blob` need that base.
pub(crate) fn access_recursion_archive<'s, 'a: 's, T>(
    blob: &'a [u8],
    aligned_fallback: &'s mut rkyv::util::AlignedVec<RECURSION_INPUT_ALIGN>,
) -> Result<(&'s T, &'a [u8], *const u8), Error>
where
    T: rkyv::Portable
        + for<'b> rkyv::bytecheck::CheckBytes<rkyv::api::high::HighValidator<'b, rkyv::rancor::Error>>,
{
    let archive_bytes: &'a [u8] = recursion_archive_bytes(blob)
        .ok_or_else(|| Error::Execution(String::from("recursion blob: bad magic or version")))?;

    let archive: &'s [u8] =
        if (archive_bytes.as_ptr() as usize).is_multiple_of(RECURSION_INPUT_ALIGN) {
            archive_bytes
        } else {
            aligned_fallback.extend_from_slice(archive_bytes);
            aligned_fallback
        };
    let archive_base = archive.as_ptr();

    let archived: &'s T = rkyv::access::<T, rkyv::rancor::Error>(archive).map_err(|e| {
        Error::Execution(format!("recursion blob: bytecheck validation failed: {e}"))
    })?;
    Ok((archived, archive_bytes, archive_base))
}

/// Result of a recursion-blob verification: the verdict plus the inner
/// proof's committed public output (zero-copy from the blob), which the
/// recursion guest folds into `program_id(...) ‖ public_output`.
pub struct RecursionVerification<'a> {
    /// Whether the inner proof verified.
    pub ok: bool,
    /// The inner proof's committed public output (zero-copy from the blob).
    pub public_output: &'a [u8],
    /// The inner ELF bytes (zero-copy from the blob).
    pub inner_elf: &'a [u8],
    /// The DECODE commitment supplied for the inner proof (zero-copy from the blob).
    pub decode_commitment: Commitment,
    /// The ELF-data-page commitments supplied for the inner proof (materialized —
    /// small, bounded by the ELF's data-page count).
    pub page_commitments: Vec<(u64, Commitment)>,
    /// Full-ELF Keccak digest of `inner_elf`, computed once here — callers
    /// folding a `program_id` (e.g. `recursion::verify_and_attest_blob`) reuse
    /// it instead of re-hashing the whole ELF.
    pub elf_digest: [u8; 32],
    /// `inner_elf`'s entry point, from the same [`Elf::load`] used to verify —
    /// callers folding a `program_id` reuse it instead of re-parsing the ELF.
    pub entry_point: u64,
}

/// Verify a recursion-input blob produced by [`encode_recursion_input`].
///
/// `proof_options` is caller-supplied (never taken from the blob — an attacker
/// could otherwise pick trivially weak options and have the guest accept as if
/// a real proof had been checked; see `bench_vs/lambda/recursion`).
///
/// The archive is read **in place**: the STARK proof is verified straight from
/// the blob with no deserialization and no per-field allocation. Only tiny
/// metadata (table counts, page ranges, page commitments) is materialized.
///
/// `blob` is untrusted (prover-supplied) input, so the archive is
/// bytecheck-validated (`rkyv::access`) before the zero-copy access — measured
/// at ~0.26% of total guest cycles, cheap enough to not be worth skipping.
pub fn verify_recursion_blob<'a>(
    blob: &'a [u8],
    proof_options: &ProofOptions,
) -> Result<RecursionVerification<'a>, Error> {
    use rkyv::rancor::Error as RkyvError;

    // In the guest the blob's archive starts at the 16-aligned archive base
    // (the wire prefix exists precisely so the archive lands aligned at
    // `PRIVATE_INPUT_START + 4 + PREFIX_LEN`), so the in-place doubleword
    // loads do not trap. A host caller's buffer carries no such guarantee
    // (`Vec<u8>` is align-1), so `access_recursion_archive` falls back to one
    // aligned copy in `aligned_fallback` when the base is misaligned.
    let mut aligned_fallback = rkyv::util::AlignedVec::<RECURSION_INPUT_ALIGN>::new();
    let (archived, archive_bytes, archive_base): (&ArchivedGuestInput, &[u8], *const u8) =
        access_recursion_archive(blob, &mut aligned_fallback)?;

    // Materialize only the small metadata; the proof stays in the buffer.
    let table_counts: TableCounts =
        rkyv::deserialize::<TableCounts, RkyvError>(&archived.vm_proof.table_counts)
            .map_err(|e| Error::Execution(format!("rkyv deserialize table_counts failed: {e}")))?;
    let runtime_page_ranges: Vec<RuntimePageRange> = rkyv::deserialize::<
        Vec<RuntimePageRange>,
        RkyvError,
    >(&archived.vm_proof.runtime_page_ranges)
    .map_err(|e| Error::Execution(format!("rkyv deserialize page ranges failed: {e}")))?;
    let page_commitments: Vec<(u64, Commitment)> = rkyv::deserialize::<
        Vec<(u64, Commitment)>,
        RkyvError,
    >(&archived.page_commitments)
    .map_err(|e| Error::Execution(format!("rkyv deserialize page commitments failed: {e}")))?;
    let num_private_input_pages = archived.vm_proof.num_private_input_pages.to_native() as usize;
    // Bytes read straight from the archived buffer (zero-copy).
    let inner_elf: &[u8] = archived.inner_elf.as_slice();
    let public_output: &[u8] = archived.vm_proof.public_output.as_slice();
    let decode_commitment: Commitment = archived.decode_commitment;

    // Rebase the returned slices onto the caller's buffer: `archived` may
    // point into the aligned fallback copy, whose lifetime ends with this
    // call. Same bytes at the same offsets in both buffers.
    let rebase = |s: &[u8]| -> &'a [u8] {
        let offset = s.as_ptr() as usize - archive_base as usize;
        &archive_bytes[offset..offset + s.len()]
    };
    let inner_elf_rebased = rebase(inner_elf);
    let public_output_rebased = rebase(public_output);

    // Single `Elf::load` and single full-ELF Keccak, shared between the
    // statement absorb below and any `program_id` fold the caller does
    // (`recursion::verify_and_attest_blob`) — see `RecursionVerification`.
    let program = Elf::load(inner_elf).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let elf_digest = statement::elf_digest(inner_elf);

    let ok = verify_proof_parts(
        MultiProofView::Archived(&archived.vm_proof.proof),
        &table_counts,
        &runtime_page_ranges,
        num_private_input_pages,
        public_output,
        &program,
        &elf_digest,
        proof_options,
        Some(decode_commitment),
        Some(&page_commitments),
    )?;

    Ok(RecursionVerification {
        ok,
        public_output: public_output_rebased,
        inner_elf: inner_elf_rebased,
        decode_commitment,
        page_commitments,
        elf_digest,
        entry_point: program.entry_point,
    })
}

/// Error type for the prover crate.
#[derive(Debug)]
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
    /// Proof contains invalid table_counts (e.g. zero for a required table)
    InvalidTableCounts(String),
    /// Continuation epoch size exponent is invalid.
    InvalidContinuationEpochSize(String),
    /// Continuation proof construction hit an internal invariant failure.
    ContinuationInvariant(String),
    /// Continuation bundle is structurally malformed (fails validation before
    /// any proof is checked).
    MalformedContinuationBundle(String),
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
            Error::Prover(msg) => write!(f, "proving error: {msg}"),
            Error::InvalidTableCounts(msg) => write!(f, "invalid table_counts: {msg}"),
            Error::InvalidContinuationEpochSize(msg) => {
                write!(f, "invalid continuation epoch size: {msg}")
            }
            Error::ContinuationInvariant(msg) => {
                write!(f, "continuation invariant failed: {msg}")
            }
            Error::MalformedContinuationBundle(msg) => {
                write!(f, "malformed continuation bundle: {msg}")
            }
            Error::HaltInNonFinalEpoch => {
                write!(
                    f,
                    "the program-terminating instruction must be in the final epoch"
                )
            }
            Error::Recursion(msg) => write!(f, "recursion helper error: {msg}"),
            Error::MalformedPageLayout(msg) => write!(f, "malformed page layout: {msg}"),
            Error::ClockPastLimit(msg) => write!(f, "clock past its limit: {msg}"),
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
/// the counted COPY, KECCAK, KECCAK_RND, ECSM, ECDAS, HINT and ECREC tables, BLAKE3
/// and IS_WH first.
fn cpu_start(include_halt: bool, counted: [usize; 9]) -> usize {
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
            table_counts.ecsm,
            table_counts.ecdas,
            table_counts.hint,
            table_counts.ecrec,
            table_counts.blake3,
            table_counts.is_wh,
        ],
    )
}

/// The CPU tables' heights as a proof declares them (the sub-proofs' trace
/// lengths), for [`VmAirs::new`]. `None` if the proof has fewer sub-proofs than
/// `table_counts` places CPU tables at.
pub(crate) fn cpu_heights_from_proofs(
    proofs: MultiProofView<'_, F, E, ()>,
    table_counts: &TableCounts,
    include_halt: bool,
) -> Option<Vec<usize>> {
    let start = cpu_proof_start(include_halt, table_counts);
    let end = start.checked_add(table_counts.cpu)?;
    (end <= proofs.len()).then(|| (start..end).map(|i| proofs.get(i).trace_length()).collect())
}

/// The CPU tables' heights of a built trace set, for [`VmAirs::new`].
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
    pub memws: Vec<VmAir>,
    pub memw_aligneds: Vec<VmAir>,
    pub loads: Vec<VmAir>,
    pub decode: VmAir,
    pub muls: Vec<VmAir>,
    pub dvrms: Vec<VmAir>,
    pub branches: Vec<VmAir>,
    pub halt: VmAir,
    pub copies: Vec<VmAir>,
    pub keccaks: Vec<VmAir>,
    pub keccak_rnds: Vec<VmAir>,
    pub keccak_rc: VmAir,
    pub blake3: VmAir,
    pub ecsms: Vec<VmAir>,
    pub ecdases: Vec<VmAir>,
    pub hints: Vec<VmAir>,
    pub ecrecs: Vec<VmAir>,
    pub is_whs: Vec<VmAir>,
    pub register: VmAir,
    pub pages: Vec<VmAir>,
    pub memw_registers: Vec<VmAir>,
    /// Whether the HALT table participates in this proof. False for intermediate
    /// continuation epochs, which do not terminate the program.
    pub include_halt: bool,
    /// Whether the BLAKE3 table participates in this proof — `table_counts
    /// .blake3 == 1`, i.e. the workload executed a BLAKE3 syscall.
    ///
    /// Unlike `include_halt`, this is NOT verifier-known a priori: `is_final`
    /// follows from the epoch's position, while "did this workload use BLAKE3"
    /// is asserted by the prover. Honouring that assertion is safe only because
    /// a false one cannot verify — see [`TableCounts::blake3`] for the
    /// Ecall-bus argument. Both sides derive this from the same bound count, so
    /// they cannot silently build different AIR sets.
    pub include_blake3: bool,
    // Auxiliary ALU / memory / CPU32 dispatch chips
    pub eqs: Vec<VmAir>,
    pub bytewises: Vec<VmAir>,
    pub stores: Vec<VmAir>,
    pub cpu32s: Vec<VmAir>,
    /// The block format's LOCAL_BYTES tables (`tables::local_bytes`), one a
    /// group that holds a local sender, after every other table in
    /// [`Self::air_refs`] order; none outside the format's local lookups.
    /// They have no trace of their own in [`Traces`]: the block's prover
    /// builds each from its group's counts.
    pub local_bytes: Vec<VmAir>,
    /// The fused memory format's MEM_LOAD and MEM_STORE tables
    /// ([`Self::with_fused_memory`]); none under the split format, and none
    /// in any proof but a block's.
    pub mem_loads: Vec<VmAir>,
    pub mem_stores: Vec<VmAir>,
    /// The word memory format's tables ([`Self::with_word_memory`]), one list
    /// a family in [`crate::tables::word_cpu::WORD_TABLES`]' order; none under any
    /// other format, and none in any proof but a block's.
    pub word_tables: [Vec<VmAir>; 7],
    /// The block's call tables ([`Self::with_call_tables`]): each stated kind's
    /// tables, the kinds in increasing order of id, after CPU32's and before
    /// the LOCAL_BYTES tables in [`Self::air_refs`] order; none outside the
    /// word memory format.
    pub call_tables: Vec<VmAir>,
}

/// What REGISTER is preprocessed against: the commitment **and** the two public
/// vectors it commits — a continuation epoch's INIT = `R_i` and FINI = `R_{i+1}`,
/// or a monolithic proof's (a block's) entry file and halted file
/// ([`RegisterFiles::halted`]).
///
/// ★ THE VECTORS TRAVEL WITH THE COMMITMENT BECAUSE THE TWO VERIFIERS BIND
/// DIFFERENT THINGS. The univariate verifier recomputes the root and compares
/// it; the multilinear one has no precomputed tree and instead checks the
/// proof's claimed openings of columns `0..n` against the values the program
/// implies, which it obtains from
/// [`stark::traits::AIR::precomputed_columns`]. Handing an AIR a commitment
/// with no columns closure therefore binds the first path and nothing at all on
/// the second. Carrying both here makes "preprocessed" mean the same thing on
/// both, and makes the omission a missing field rather than a silent `None`.
pub struct RegisterPreprocessed<'a> {
    /// The root, for the univariate verifier.
    pub commitment: Commitment,
    /// `R_i`, the epoch's starting register file — the verifier's own value:
    /// the ELF's entry point for epoch 0, the previous epoch's proved `reg_fini`
    /// after that.
    pub init: &'a [u32],
    /// `R_{i+1}`, the epoch's final register file as the proof states it.
    pub fini: &'a [u32],
}

/// REGISTER's preprocessing, owned: the two register files and their root, so a
/// call site hands [`Self::preprocessed`] to [`VmAirs::new`]. A monolithic proof
/// or a block takes [`Self::halted`]: INIT from the ELF's entry point, FINI
/// pinned to the halted file (`register::halted_fini`: every register zero but
/// x254, the committed byte count, and the PC at 1).
pub(crate) struct RegisterFiles {
    commitment: Commitment,
    init: Vec<u32>,
    fini: Vec<u32>,
}

impl RegisterFiles {
    /// INIT `init`, FINI `fini`, and their root.
    pub(crate) fn new(proof_options: &ProofOptions, init: Vec<u32>, fini: Vec<u32>) -> Self {
        let commitment = register::compute_precomputed_commitment(proof_options, &init, &fini);
        Self {
            commitment,
            init,
            fini,
        }
    }

    /// The halted files of a run from `entry_point` that committed
    /// `committed_bytes` bytes.
    pub(crate) fn halted(
        proof_options: &ProofOptions,
        entry_point: u64,
        committed_bytes: u32,
    ) -> Self {
        Self::new(
            proof_options,
            register::register_init_from_entry_point(entry_point),
            register::halted_fini(committed_bytes),
        )
    }

    /// The files' root (the univariate verifier's).
    #[cfg(test)]
    pub(crate) fn commitment(&self) -> Commitment {
        self.commitment
    }

    pub(crate) fn preprocessed(&self) -> RegisterPreprocessed<'_> {
        RegisterPreprocessed {
            commitment: self.commitment,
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
}

impl BlockAirInputs {
    pub(crate) fn new(
        opts: &ProofOptions,
        program: &Elf,
        cpu_heights: Vec<usize>,
        public_output: &[u8],
    ) -> Result<Self, Error> {
        crate::tables::cpu::validate_heights(&cpu_heights)?;
        let committed = u32::try_from(public_output.len()).map_err(|_| {
            Error::InvalidTableCounts("the public output exceeds u32 range".to_string())
        })?;
        Ok(Self {
            cpu_heights,
            cpu_start: 0,
            register: RegisterFiles::halted(opts, program.entry_point, committed),
        })
    }
}

/// A block's AIRs: every table of `table_counts`, HALT included, the CPU
/// tables at `inputs`' heights, REGISTER's FINI pinned to the halted file,
/// KECCAK_RND's byte checks as `keccak_rnd` sends them and MEMW_A's timestamp
/// order in `memw_aligned`'s form, the registers in `registers`' and ECDAS's
/// relations in `ecdas`' (the block format's).
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_airs(
    program: &Elf,
    opts: &ProofOptions,
    page_configs: &[crate::tables::page::PageConfig],
    table_counts: &TableCounts,
    inputs: &BlockAirInputs,
    keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm,
    memw_aligned: crate::tables::memw_aligned::MemwAlignedOrder,
    registers: crate::tables::register::RegisterFormat,
    ecdas: crate::tables::ecdas::EcdasForm,
) -> VmAirs {
    let mut airs = VmAirs::new_at(
        program,
        opts,
        false,
        page_configs,
        table_counts,
        &inputs.cpu_heights,
        None,
        true,
        None,
        inputs.register.preprocessed(),
        inputs.cpu_start,
    );
    if keccak_rnd != crate::tables::keccak_rnd::KeccakRndForm::Full {
        airs.keccak_rnds = (0..airs.keccak_rnds.len())
            .map(|i| {
                Box::new(
                    crate::test_utils::create_keccak_rnd_air_for(opts, keccak_rnd)
                        .with_name(&format!("KECCAK_RND[{i}]")),
                ) as VmAir
            })
            .collect();
    }
    if memw_aligned != crate::tables::memw_aligned::MemwAlignedOrder::Lt {
        airs.memw_aligneds = (0..airs.memw_aligneds.len())
            .map(|i| {
                Box::new(
                    crate::test_utils::create_memw_aligned_air_for(opts, memw_aligned)
                        .with_name(&format!("MEMW_A[{i}]")),
                ) as VmAir
            })
            .collect();
    }
    if registers == crate::tables::register::RegisterFormat::InRow {
        airs.swap_in_row_registers(opts, inputs);
    }
    if ecdas != crate::tables::ecdas::EcdasForm::Bytes {
        airs.ecdases = (0..airs.ecdases.len())
            .map(|i| crate::test_utils::create_ecdas_air_for(opts, ecdas, &format!("ECDAS[{i}]")))
            .collect();
    }
    airs
}

impl VmAirs {
    /// The in-row register format's four families in place of today's
    /// (`tables::register::RegisterFormat::InRow`): CPU at its 42 columns and
    /// in-row interactions, the residual register table in MEMW_R's slot (the same names and counts:
    /// the block's routes and its statement read them), REGISTER a register a
    /// row, HALT with its PC bridge on the REG bus.
    pub(crate) fn swap_in_row_registers(&mut self, opts: &ProofOptions, inputs: &BlockAirInputs) {
        use crate::tables::{cpu, register};
        let heights = &inputs.cpu_heights;
        self.cpus = heights
            .iter()
            .zip(cpu::timestamp_bases(heights))
            .enumerate()
            .map(|(i, (&height, ts_base))| {
                Box::new(
                    crate::test_utils::create_cpu_air_inrow(
                        opts,
                        ts_base + cpu::TIMESTAMP_STRIDE * inputs.cpu_start as u64,
                    )
                    .with_name(&format!("CPU[{i}]"))
                    .with_lazy_preprocessed_columns(
                        cpu::lazy_timestamp_commitment(opts, height),
                        cpu::NUM_PRECOMPUTED_COLS,
                        Arc::new(move || vec![cpu::timestamp_column(height)]),
                    ),
                ) as VmAir
            })
            .collect();
        self.memw_registers = (0..self.memw_registers.len())
            .map(|i| {
                Box::new(
                    crate::test_utils::create_register_residual_air(opts)
                        .with_name(&format!("MEMW_R[{i}]")),
                ) as VmAir
            })
            .collect();
        let rows: u64 = heights.iter().map(|&h| h as u64).sum();
        let final_pc_ts = cpu::final_pc_timestamp(rows + inputs.cpu_start as u64);
        let files = inputs.register.preprocessed();
        let (init, fini) = (files.init.to_vec(), files.fini.to_vec());
        self.register = Box::new(
            crate::test_utils::create_register_air_inrow(opts, final_pc_ts)
                .with_name("REGISTER")
                .with_lazy_preprocessed_columns(
                    register::inrow::lazy_commitment(opts, &init, &fini),
                    register::inrow::NUM_PREPROCESSED_COLS,
                    Arc::new(move || register::inrow::preprocessed_columns(&init, &fini)),
                ),
        );
        self.halt = Box::new(crate::test_utils::create_halt_air_inrow(opts).with_name("HALT"));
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
                self.memws.len(),
                self.memw_aligneds.len(),
                self.loads.len(),
                self.muls.len(),
                self.dvrms.len(),
                self.branches.len(),
                self.copies.len(),
                self.keccaks.len(),
                self.keccak_rnds.len(),
                self.ecsms.len(),
                self.ecdases.len(),
                self.hints.len(),
                self.ecrecs.len(),
                self.is_whs.len(),
                self.pages.len(),
                self.memw_registers.len(),
                self.eqs.len(),
                self.bytewises.len(),
                self.stores.len(),
                self.cpu32s.len(),
                self.mem_loads.len(),
                self.mem_stores.len(),
                self.word_tables.iter().map(Vec::len).sum::<usize>(),
                self.call_tables.len()
            ],
            [
                traces.cpus.len(),
                traces.lts.len(),
                traces.shifts.len(),
                traces.memws.len(),
                traces.memw_aligneds.len(),
                traces.loads.len(),
                traces.muls.len(),
                traces.dvrms.len(),
                traces.branches.len(),
                traces.copies.len(),
                traces.keccaks.len(),
                traces.keccak_rnds.len(),
                traces.ecsms.len(),
                traces.ecdases.len(),
                traces.hints.len(),
                traces.ecrecs.len(),
                traces.is_whs.len(),
                traces.pages.len(),
                traces.memw_registers.len(),
                traces.eqs.len(),
                traces.bytewises.len(),
                traces.stores.len(),
                traces.cpu32s.len(),
                traces.mem_loads.len(),
                traces.mem_stores.len(),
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
        for (air, trace) in self.ecsms.iter().zip(traces.ecsms.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.ecdases.iter().zip(traces.ecdases.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.hints.iter().zip(traces.hints.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.ecrecs.iter().zip(traces.ecrecs.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        // ★ BLAKE3 closes the accelerator group rather than keeping the slot it
        // held between KECCAK_RC and ECSM. That slot no longer exists: the six
        // accelerators stopped being always-on tables in the leading block and
        // became counted ones here, and BLAKE3 is the same kind of chip — 0 or 1
        // by `TableCounts::blake3`. Its position is a layout choice, and the only
        // obligation is that `air_refs` below makes the identical one: those two
        // orders ARE the proof's sub-proof layout.
        if self.include_blake3 {
            pairs.push((self.blake3.as_ref(), &mut traces.blake3, &()));
        }
        // IS_WH (0 or 1, main's range check for KECCAK's state addresses) after
        // the accelerators, in both orders.
        for (air, trace) in self.is_whs.iter().zip(traces.is_whs.iter_mut()) {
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
        for (air, trace) in self.memws.iter().zip(traces.memws.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self
            .memw_aligneds
            .iter()
            .zip(traces.memw_aligneds.iter_mut())
        {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.loads.iter().zip(traces.loads.iter_mut()) {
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
        for (air, trace) in self.stores.iter().zip(traces.stores.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        // The fused memory format's tables, right after STORE's, in both
        // orders.
        for (air, trace) in self.mem_loads.iter().zip(traces.mem_loads.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        for (air, trace) in self.mem_stores.iter().zip(traces.mem_stores.iter_mut()) {
            pairs.push((air.as_ref(), trace, &()));
        }
        // The word memory format's tables, after the fused ones' place.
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
        for air in &self.ecsms {
            refs.push(air.as_ref());
        }
        for air in &self.ecdases {
            refs.push(air.as_ref());
        }
        for air in &self.hints {
            refs.push(air.as_ref());
        }
        for air in &self.ecrecs {
            refs.push(air.as_ref());
        }
        // The same slot as `air_trace_pairs`: these two orders ARE the proof's
        // layout, and must move together.
        if self.include_blake3 {
            refs.push(self.blake3.as_ref());
        }
        // IS_WH after the accelerators that send to it, in both orders.
        for air in &self.is_whs {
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
                    self.ecsms.len(),
                    self.ecdases.len(),
                    self.hints.len(),
                    self.ecrecs.len(),
                    usize::from(self.include_blake3),
                    self.is_whs.len(),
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
        for air in &self.memws {
            refs.push(air.as_ref());
        }
        for air in &self.memw_aligneds {
            refs.push(air.as_ref());
        }
        for air in &self.loads {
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
        for air in &self.stores {
            refs.push(air.as_ref());
        }
        for air in &self.mem_loads {
            refs.push(air.as_ref());
        }
        for air in &self.mem_stores {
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
    /// `page_configs`/`table_counts` give the PAGE bases and split-table chunk
    /// counts.
    ///
    /// `decode_commitment`/`page_commitments`, when `Some`, are used directly
    /// (skipping the FFT + Merkle build) for the DECODE root and any matching
    /// ELF-data page (keyed by `page_base`); `None` or unmatched pages recompute
    /// from the ELF. Zero-init pages always use the shared compile-time constant.
    ///
    /// Supplied roots are used verbatim and NOT checked against `elf`. A wrong
    /// caller-constant root is rejected (mismatches the proof root or diverges
    /// Fiat-Shamir); a consistent prover-supplied mismatch is NOT — such
    /// callers must bind identity externally (see `recursion::check_attestation`).
    ///
    /// `register_commitment` is the REGISTER preprocessed root (OFFSET, INIT,
    /// FINI, IS_PC): [`register::halted_commitment`] for a monolithic proof, or the
    /// epoch's `R_i`/`R_{i+1}` for a continuation epoch.
    ///
    /// `cpu_heights` are the CPU tables' heights, in order (`table_counts.cpu` of
    /// them; the trace heights on the prove side, the sub-proofs' trace lengths on
    /// the verify side, see [`cpu_heights_from_proofs`]). They fix each CPU
    /// table's preprocessed TIMESTAMP commitment and timestamp base, and the final
    /// PC timestamp REGISTER consumes x255 at. Callers check them with
    /// [`tables::cpu::validate_heights`] first.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        elf: &Elf,
        proof_options: &ProofOptions,
        minimal_bitwise: bool,
        page_configs: &[crate::tables::page::PageConfig],
        table_counts: &TableCounts,
        cpu_heights: &[usize],
        decode_commitment: Option<Commitment>,
        include_halt: bool,
        page_commitments: Option<&[(u64, Commitment)]>,
        register_preprocessed: RegisterPreprocessed<'_>,
    ) -> Self {
        Self::new_at(
            elf,
            proof_options,
            minimal_bitwise,
            page_configs,
            table_counts,
            cpu_heights,
            decode_commitment,
            include_halt,
            page_commitments,
            register_preprocessed,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_at(
        elf: &Elf,
        proof_options: &ProofOptions,
        minimal_bitwise: bool,
        page_configs: &[crate::tables::page::PageConfig],
        table_counts: &TableCounts,
        cpu_heights: &[usize],
        decode_commitment: Option<Commitment>,
        include_halt: bool,
        page_commitments: Option<&[(u64, Commitment)]>,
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
                    .with_name(&format!("CPU[{}]", i))
                    .with_lazy_preprocessed_columns(
                        tables::cpu::lazy_timestamp_commitment(proof_options, height),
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
            Box::new(
                create_bitwise_air(proof_options).with_lazy_preprocessed_columns(
                    bitwise::lazy_commitment(proof_options),
                    bitwise::NUM_PRECOMPUTED_COLS,
                    Arc::new(bitwise::preprocessed_columns),
                ),
            )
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
        let memws: Vec<_> = (0..table_counts.memw)
            .map(|i| {
                Box::new(create_memw_air(proof_options).with_name(&format!("MEMW[{}]", i))) as VmAir
            })
            .collect();
        let memw_aligneds: Vec<_> = (0..table_counts.memw_aligned)
            .map(|i| {
                Box::new(
                    create_memw_aligned_air(proof_options).with_name(&format!("MEMW_A[{}]", i)),
                ) as VmAir
            })
            .collect();
        let loads: Vec<_> = (0..table_counts.load)
            .map(|i| {
                Box::new(create_load_air(proof_options).with_name(&format!("LOAD[{}]", i))) as VmAir
            })
            .collect();
        let decode: VmAir = {
            // The instruction map, decoded once here rather than on every call:
            // only the multilinear verifier asks, but it asks per proof.
            let instructions = Arc::new(
                decode::instructions_from_elf(elf).expect("the ELF decodes into instructions"),
            );
            // Deferred: the commitment is an LDE and a Merkle tree over the
            // program's whole instruction table, and only the univariate path
            // compares it — the multilinear one checks the columns instead.
            // Both leaf layouts (S2): the one-row root is computed on first
            // use, never taken from a supplied row-pair root.
            let decode_root =
                decode::lazy_commitment(instructions.clone(), proof_options, decode_commitment);
            Box::new(
                create_decode_air(proof_options).with_lazy_preprocessed_columns(
                    decode_root,
                    decode::NUM_PRECOMPUTED_COLS,
                    Arc::new(move || decode::preprocessed_columns(&instructions)),
                ),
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
        let halt: VmAir = Box::new(create_halt_air(proof_options));
        let copies: Vec<_> = (0..table_counts.copy)
            .map(|i| {
                Box::new(create_copy_air(proof_options).with_name(&format!("COPY[{i}]"))) as VmAir
            })
            .collect();
        let keccaks: Vec<_> = (0..table_counts.keccak)
            .map(|i| {
                Box::new(create_keccak_air(proof_options).with_name(&format!("KECCAK[{i}]")))
                    as VmAir
            })
            .collect();
        let keccak_rnds: Vec<_> = (0..table_counts.keccak_rnd)
            .map(|i| {
                Box::new(
                    create_keccak_rnd_air(proof_options).with_name(&format!("KECCAK_RND[{i}]")),
                ) as VmAir
            })
            .collect();
        let blake3: VmAir = Box::new(create_blake3_air(proof_options));
        // The columns, not just the commitment: the multilinear path checks the
        // precomputed columns' claimed openings rather than comparing a root, so
        // without the generator it cannot tell a real preprocessed table from a
        // forged one. The univariate path ignores the extra argument.
        let keccak_rc: VmAir = Box::new(
            create_keccak_rc_air(proof_options).with_lazy_preprocessed_columns(
                tables::keccak_rc::lazy_commitment(proof_options),
                tables::keccak_rc::NUM_PRECOMPUTED_COLS,
                Arc::new(tables::keccak_rc::preprocessed_columns),
            ),
        );
        let ecsms: Vec<_> = (0..table_counts.ecsm)
            .map(|i| {
                Box::new(create_ecsm_air(proof_options).with_name(&format!("ECSM[{i}]"))) as VmAir
            })
            .collect();
        let ecdases: Vec<_> = (0..table_counts.ecdas)
            .map(|i| {
                Box::new(create_ecdas_air(proof_options).with_name(&format!("ECDAS[{i}]"))) as VmAir
            })
            .collect();
        let hints: Vec<_> = (0..table_counts.hint)
            .map(|i| {
                Box::new(create_hint_air(proof_options).with_name(&format!("HINT[{i}]"))) as VmAir
            })
            .collect();
        let ecrecs: Vec<_> = (0..table_counts.ecrec)
            .map(|i| {
                Box::new(create_ecrec_air(proof_options).with_name(&format!("ECREC[{i}]"))) as VmAir
            })
            .collect();
        let is_whs: Vec<_> = (0..table_counts.is_wh)
            .map(|i| {
                Box::new(create_is_wh_air(proof_options).with_name(&format!("IS_WH[{i}]"))) as VmAir
            })
            .collect();
        // ⚠ THE COLUMNS, NOT ONLY THE COMMITMENT. `with_preprocessed` alone
        // leaves `precomputed_columns()` empty, and the multilinear verifier
        // checks exactly that list — an empty one in zero iterations. INIT and
        // FINI (the epoch's `R_i` and `R_{i+1}`, or a monolithic proof's entry
        // file and halted file) bind only through the columns on that path.
        let RegisterPreprocessed {
            commitment,
            init,
            fini,
        } = register_preprocessed;
        let root = register::lazy_commitment(proof_options, commitment, init, fini);
        let (init, fini) = (init.to_vec(), fini.to_vec());
        // Named "REGISTER" whatever `final_pc_ts` is, as CPU tables are named by
        // position: the block's routes, stream names and families read the name.
        let register: VmAir = Box::new(
            create_register_air(proof_options, final_pc_ts)
                .with_name("REGISTER")
                .with_lazy_preprocessed_columns(
                    root,
                    register::NUM_PREPROCESSED_COLS,
                    Arc::new(move || register::preprocessed_columns(&init, &fini)),
                ),
        );
        // Every zero-init page shares one preprocessed commitment: OFFSET is
        // page-relative and INIT is all-zero, so it depends only on
        // (blowup, coset) — all fixed here. Compute it once (static const
        // when shipped, else a single recompute) rather than per page. Every
        // program has at least one zero-init page (the stack is zero-
        // initialized), so this commitment is always used.
        let zero_init_commitment = page::zero_init_preprocessed_commitment(proof_options);

        #[cfg(test)]
        PAGE_AIRS_BUILT.with(|built| built.set(built.get() + page_configs.len()));
        let pages: Vec<VmAir> = page_configs
            .iter()
            .map(|config| -> VmAir {
                let air = create_page_air(proof_options, config.page_base);
                if config.is_private_input {
                    // Private-input pages: INIT holds the private input, so it stays a
                    // main-trace column the verifier never recomputes. OFFSET does NOT
                    // get that treatment — it is the row's address
                    // (`address_lo = page_base_lo + OFFSET`), and nothing else in the
                    // system constrains it: PAGE has `EmptyConstraints` and no
                    // constraint references the column. Left uncommitted, a witness can
                    // point a row at any address sharing the page's high limb and mint a
                    // second, forged memory history for it — the init/final sets stop
                    // holding exactly one entry per address, which is the property the
                    // offline memory-checking argument rests on.
                    //
                    // Committing OFFSET alone publishes nothing: it is the dense
                    // `0..page_size-1` enumeration, byte-identical for every page
                    // regardless of program or input.
                    Box::new(air.with_lazy_preprocessed_columns(
                        page::private_page_lazy_commitment(proof_options),
                        page::NUM_PREPROCESSED_COLS_PRIVATE,
                        Arc::new(|| vec![page::offset_column()]),
                    ))
                } else if config.init_values.is_none() {
                    // Zero-init pages: the shared commitment computed once above.
                    let config = config.clone();
                    Box::new(air.with_lazy_preprocessed_columns(
                        page::zero_init_lazy_commitment_from(zero_init_commitment, proof_options),
                        page::NUM_PREPROCESSED_COLS,
                        Arc::new(move || page::preprocessed_columns(&config)),
                    ))
                } else {
                    // ELF data pages: INIT is program-specific, so the commitment is
                    // per-page. Prefer a caller-supplied `(page_base, commitment)`
                    // (recursion guest); otherwise recompute from the ELF.
                    // Deferred when it has to be computed: two dozen pages of
                    // LDE and Merkle that only the univariate path compares.
                    let supplied = page_commitments
                        .unwrap_or(&[])
                        .iter()
                        .find(|(pb, _)| *pb == config.page_base)
                        .map(|(_, c)| *c);
                    let commitment =
                        page::data_page_lazy_commitment(config, proof_options, supplied);
                    let config = config.clone();
                    Box::new(air.with_lazy_preprocessed_columns(
                        commitment,
                        page::NUM_PREPROCESSED_COLS,
                        Arc::new(move || page::preprocessed_columns(&config)),
                    ))
                }
            })
            .collect();
        let memw_registers: Vec<_> = (0..table_counts.memw_register)
            .map(|i| {
                Box::new(
                    create_memw_register_air(proof_options).with_name(&format!("MEMW_R[{}]", i)),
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
        let stores: Vec<_> = (0..table_counts.store)
            .map(|i| {
                Box::new(create_store_air(proof_options).with_name(&format!("STORE[{}]", i)))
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
            memws,
            memw_aligneds,
            loads,
            decode,
            muls,
            dvrms,
            branches,
            halt,
            copies,
            keccaks,
            keccak_rnds,
            keccak_rc,
            blake3,
            ecsms,
            ecdases,
            hints,
            ecrecs,
            is_whs,
            register,
            pages,
            memw_registers,
            include_halt,
            include_blake3: table_counts.blake3 == 1,
            eqs,
            bytewises,
            stores,
            cpu32s,
            local_bytes: Vec::new(),
            mem_loads: Vec::new(),
            mem_stores: Vec::new(),
            word_tables: std::array::from_fn(|_| Vec::new()),
            call_tables: Vec::new(),
        }
    }

    /// The call tables `tables` states (the verifier's reading of a statement,
    /// [`call_tables::call_tables_under`]: kinds in increasing order of id),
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
        self.local_bytes = (0..count)
            .map(|j| {
                // A test's LOCAL_BYTES of another definition
                // ([`LOCAL_BYTES_INTERACTIONS_FOR_TEST`]).
                #[cfg(test)]
                if let Some(interactions) =
                    LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| c.borrow().clone())
                {
                    return Box::new(
                        crate::test_utils::create_local_bytes_air_with(opts, interactions)
                            .with_name(&format!("LOCAL_BYTES[{j}]")),
                    ) as VmAir;
                }
                Box::new(
                    crate::test_utils::create_local_bytes_air(opts)
                        .with_name(&format!("LOCAL_BYTES[{j}]")),
                ) as VmAir
            })
            .collect();
    }

    /// The fused memory format's tables in this set: `counts[0]` MEM_LOAD and
    /// `counts[1]` MEM_STORE tables, named `MEM_LOAD[i]` and `MEM_STORE[i]`
    /// (`tables::fused_memory::MemoryFormat::Fused`). They sit right after
    /// STORE's in both orders.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn with_fused_memory(&mut self, opts: &ProofOptions, counts: [usize; 2]) {
        self.mem_loads = (0..counts[0])
            .map(|i| {
                Box::new(
                    crate::test_utils::create_mem_load_air(opts)
                        .with_name(&format!("MEM_LOAD[{i}]")),
                ) as VmAir
            })
            .collect();
        self.mem_stores = (0..counts[1])
            .map(|i| {
                Box::new(
                    crate::test_utils::create_mem_store_air(opts)
                        .with_name(&format!("MEM_STORE[{i}]")),
                ) as VmAir
            })
            .collect();
    }

    /// This set under the word memory format
    /// (`tables::fused_memory::MemoryFormat::Words`): each page table PAGE_W
    /// in PAGE's place (`page_configs` are this set's pages, in order), and
    /// `counts[k]` tables of each word family `k`
    /// ([`crate::tables::word_cpu::WORD_TABLES`]: the CPU's six by the words an
    /// access touches, then MEMW_W), named `<family>[i]`, after the fused
    /// tables' place; and each KECCAK table KECCAK_W, each ECREC table
    /// ECREC_W and each COPY table COPY_W, in their places. Refuses a page PAGE_W cannot hold (a base that
    /// is not page-aligned) or a page list that is not this set's.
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
    /// each table's AIR in PAGE's place, in the tables' order: one PAGE_W
    /// table a page at 0. The set holds a PAGE table for each of
    /// `page_configs`, or none (the block's, built with no PAGE AIR to replace:
    /// `block_whir::page_air_pages`). Refuses a page list or a run the rule
    /// refuses.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn with_word_memory_at(
        &mut self,
        opts: &ProofOptions,
        counts: [usize; 7],
        page_configs: &[crate::tables::page::PageConfig],
        page_run_log2: u8,
    ) -> Result<(), Error> {
        if !self.pages.is_empty() && page_configs.len() != self.pages.len() {
            return Err(Error::Prover(format!(
                "{} page configs for {} page tables",
                page_configs.len(),
                self.pages.len()
            )));
        }
        let tables = crate::tables::page_w::page_tables(page_configs, page_run_log2)
            .map_err(Error::Prover)?;
        self.pages = tables
            .iter()
            .map(|table| crate::test_utils::create_page_table_air(opts, table, page_configs))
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
                        Box::new(crate::test_utils::create_mem_load8_air(opts).with_name(&name))
                    }
                    "MEM_STORE8" => {
                        Box::new(crate::test_utils::create_mem_store8_air(opts).with_name(&name))
                    }
                    "MEM_LOADW" => {
                        Box::new(crate::test_utils::create_mem_loadw_air(opts).with_name(&name))
                    }
                    "MEM_STOREW" => {
                        Box::new(crate::test_utils::create_mem_storew_air(opts).with_name(&name))
                    }
                    "MEM_LOAD2W" => {
                        Box::new(crate::test_utils::create_mem_load2w_air(opts).with_name(&name))
                    }
                    "MEM_STORE2W" => {
                        Box::new(crate::test_utils::create_mem_store2w_air(opts).with_name(&name))
                    }
                    _ => Box::new(crate::test_utils::create_memw_w_air(opts).with_name(&name)),
                };
                tables.push(air);
            }
        }
        self.word_tables = word_tables;
        // KECCAK's tables are KECCAK_W's under the word format, ECREC's
        // ECREC_W's, COPY's COPY_W's: the same counts, in their places.
        self.ecrecs = (0..self.ecrecs.len())
            .map(|i| {
                Box::new(
                    crate::test_utils::create_ecrec_w_air(opts)
                        .with_name(&format!("{}[{i}]", crate::tables::ecrec_w::NAME)),
                ) as VmAir
            })
            .collect();
        self.keccaks = (0..self.keccaks.len())
            .map(|i| {
                Box::new(
                    crate::test_utils::create_keccak_w_air(opts)
                        .with_name(&format!("{}[{i}]", crate::tables::keccak_w::NAME)),
                ) as VmAir
            })
            .collect();
        self.copies = (0..self.copies.len())
            .map(|i| {
                Box::new(
                    crate::test_utils::create_copy_w_air(opts)
                        .with_name(&format!("{}[{i}]", crate::tables::copy_w::NAME)),
                ) as VmAir
            })
            .collect();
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

/// Replay the prover's Phase A (main trace commitments) to recover the shared
/// LogUp challenges (z, alpha), over a proof view (owned or archived-in-place)
/// — no `MultiProof` deserialization required either way.
///
/// Generic over the transcript for the same reason as `absorb_lfm_statement`:
/// the replay is `append_bytes` plus `sample_field_element`, both on
/// `IsTranscript`, so it is the same replay under any sponge.
///
/// ★ The preprocessed root absorbed is the one of the table's LEAF LAYOUT
/// (S2), resolved exactly as the STARK prover and verifier resolve it —
/// `stark::leaf_layout::table_leaf_layout(air, proof.trace_length())`, then
/// `air.precomputed_commitment_for(layout)` — because that is the root the
/// prover absorbed before sampling `z` and `α`. Absorbing the row-pair root
/// for a one-row table replays a different transcript: the recovered `z`, `α`
/// differ from the prover's, so every expected bus balance that depends on
/// them (the LFM public words, the VM commit bus) is wrong and an honest proof
/// is rejected. At the default format every layout is row pairs and this is
/// the row-pair root, byte for byte what was absorbed before.
///
/// `None` = a preprocessed table has no root for its layout (never recomputed),
/// or a sub-proof claims a trace length no proof can have
/// (`stark::domain::trace_length_in_range`, checked before the layout is
/// derived from it): the caller rejects, exactly as the STARK verifier would.
pub(crate) fn replay_transcript_phase_a_view<'p>(
    airs: &[&dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>],
    proofs: impl ProofViewSource<'p, F, E, ()>,
    transcript: &mut impl IsTranscript<E>,
) -> Option<(FieldElement<E>, FieldElement<E>)> {
    for (air, proof) in airs.iter().zip(proofs.view_iter()) {
        if !stark::domain::trace_length_in_range(*air, proof.trace_length()) {
            return None;
        }
        if air.is_preprocessed() {
            let layout = stark::leaf_layout::table_leaf_layout(*air, proof.trace_length());
            transcript.append_bytes(&air.precomputed_commitment_for(layout)?);
        }
        transcript.append_bytes(proof.lde_trace_main_merkle_root());
    }
    let z: FieldElement<E> = transcript.sample_field_element();
    let alpha: FieldElement<E> = transcript.sample_field_element();
    Some((z, alpha))
}

/// Computes the expected COMMIT bus balance for a proof view slice (owned or
/// archived-in-place).
pub(crate) fn compute_expected_commit_bus_balance_view<'p>(
    airs: &[&dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>],
    proofs: impl ProofViewSource<'p, F, E, ()>,
    public_output_bytes: &[u8],
    start_index: u64,
    // Any transcript, not the byte one by name: the block path's transcript is
    // whatever `hash_pin` pins, and on an algebraic branch that is a different
    // TYPE rather than the same type over a different digest.
    transcript: &mut impl crypto::fiat_shamir::is_transcript::IsTranscript<E>,
) -> Option<FieldElement<E>> {
    let (z, alpha) = replay_transcript_phase_a_view(airs, proofs, transcript)?;
    compute_commit_bus_offset(public_output_bytes, start_index, &z, &alpha)
}

/// Bind the final cross-epoch GlobalMemory proof to the per-epoch proofs.
///
/// The final proof commits one local-to-global sub-table per epoch as its first
/// `N` tables, so `final_proof.get(i).lde_trace_main_merkle_root()` is epoch
/// `i`'s L2G commitment. `epoch_l2g_roots[i]` is the same root as committed in
/// epoch `i`'s own proof. Equal roots prove the cross-epoch matching ran over
/// the very same L2G tables the epochs committed (shared commitments).
///
/// `final_proof` is a [`MultiProofView`] (owned or archived-in-place), so this
/// reads straight off either representation with no `MultiProof` deserialization.
///
/// Called by `continuation::verify_continuation_view`; also exercised by the
/// local-to-global bus tests.
pub(crate) fn verify_l2g_commitment_binding_view(
    epoch_l2g_roots: &[Commitment],
    final_proof: MultiProofView<'_, F, E, ()>,
) -> bool {
    final_proof.len() >= epoch_l2g_roots.len()
        && epoch_l2g_roots
            .iter()
            .enumerate()
            .all(|(i, root)| *final_proof.get(i).lde_trace_main_merkle_root() == *root)
}

// =============================================================================
// Public API: Prove / Verify
// =============================================================================

/// Prove an ELF binary execution. Returns a serializable proof bundle.
pub fn prove(elf_bytes: &[u8]) -> Result<VmProof, Error> {
    prove_with_inputs(elf_bytes, &[])
}

/// Prove an ELF binary execution with private inputs. Returns a serializable proof bundle.
pub fn prove_with_inputs(elf_bytes: &[u8], private_inputs: &[u8]) -> Result<VmProof, Error> {
    prove_with_options_and_inputs(
        elf_bytes,
        private_inputs,
        &GoldilocksCubicProofOptions::with_blowup(2)
            .map(security_posture::stark_options)
            .expect("blowup=2 is always valid"),
        &MaxRowsConfig::default(),
    )
}

/// Count the total number of main-trace and auxiliary-trace field elements without
/// running the STARK proof step.
///
/// Returns `(main_elements, aux_elements)` where `main_elements` is the sum of
/// `rows × columns` over all main (base-field) trace columns, and `aux_elements`
/// is the sum of `rows × ⌈bus_interactions/2⌉` over all tables — i.e. the number
/// of committed extension-field columns times rows (LogUp batching packs two
/// interactions per column).
pub fn count_elements(elf_bytes: &[u8], private_inputs: &[u8]) -> Result<(u64, u64), Error> {
    let program = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let executor = Executor::new(&program, private_inputs.to_vec())
        .map_err(|e| Error::Execution(format!("{e}")))?;
    let result = executor
        .run()
        .map_err(|e| Error::Execution(format!("{e}")))?;
    let traces = Traces::from_elf_and_logs(
        &program,
        &result.logs,
        &MaxRowsConfig::default(),
        private_inputs,
    )?;
    Ok((
        traces.total_field_elements(),
        traces.total_auxiliary_field_elements(),
    ))
}

/// Prove an ELF binary execution with custom proof options and max rows config.
pub fn prove_with_options(
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    max_rows: &MaxRowsConfig,
) -> Result<VmProof, Error> {
    prove_with_options_and_inputs(elf_bytes, &[], proof_options, max_rows)
}

/// Prove an ELF binary execution with custom proof options, max rows config,
/// and explicit private inputs.
pub fn prove_with_options_and_inputs(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    max_rows: &MaxRowsConfig,
) -> Result<VmProof, Error> {
    #[cfg(feature = "instruments")]
    let total_start = std::time::Instant::now();
    #[cfg(feature = "instruments")]
    stark::instruments::reset_timeline();
    #[cfg(feature = "instruments")]
    let __root = stark::instruments::span("prove_total");
    #[cfg(feature = "instruments")]
    let heap_before = stark::instruments::heap_bytes();

    // A CPU chunk size the verifier would refuse fails here, not after the run.
    tables::cpu::validate_max_rows(max_rows.cpu)?;

    // Phase 1: Execute (ELF load + run)
    #[cfg(feature = "instruments")]
    let phase_start = std::time::Instant::now();
    #[cfg(feature = "instruments")]
    let __sp = stark::instruments::span("execute");

    let program = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let executor = Executor::new(&program, private_inputs.to_vec())
        .map_err(|e| Error::Execution(format!("{e}")))?;
    let result = executor
        .run()
        .map_err(|e| Error::Execution(format!("{e}")))?;
    // A run over the per-proof CPU row bound fails here, before the trace build.
    tables::cpu::validate_heights(&tables::cpu::table_heights(result.logs.len(), max_rows.cpu))?;

    #[cfg(feature = "instruments")]
    drop(__sp);
    #[cfg(feature = "instruments")]
    let execute_elapsed = phase_start.elapsed();
    #[cfg(feature = "instruments")]
    let heap_after_execute = stark::instruments::heap_bytes();

    // Phase 2: Trace build
    #[cfg(feature = "instruments")]
    let phase_start = std::time::Instant::now();
    #[cfg(feature = "instruments")]
    let __sp = stark::instruments::span("trace_build");

    let mut traces = Traces::from_elf_and_logs(&program, &result.logs, max_rows, private_inputs)?;
    debug_assert_eq!(
        traces.public_output_bytes, result.return_values.memory_values,
        "public output diverged between executor view and trace reconstruction"
    );
    drop(result);

    #[cfg(feature = "instruments")]
    drop(__sp);
    #[cfg(feature = "instruments")]
    let trace_build_elapsed = phase_start.elapsed();
    #[cfg(feature = "instruments")]
    let heap_after_trace = stark::instruments::heap_bytes();

    // Phase 3: AIR construction
    #[cfg(feature = "instruments")]
    let phase_start = std::time::Instant::now();
    #[cfg(feature = "instruments")]
    let __sp = stark::instruments::span("air_construction");

    let table_counts = traces.table_counts();
    let cpu_heights = cpu_heights_from_traces(&traces);
    tables::cpu::validate_heights(&cpu_heights)?;
    let committed_bytes = u32::try_from(traces.public_output_bytes.len())
        .map_err(|_| Error::Prover("public output exceeds u32 range".to_string()))?;
    let airs = VmAirs::new(
        &program,
        proof_options,
        false,
        &traces.page_configs,
        &table_counts,
        &cpu_heights,
        None,
        true,
        None,
        RegisterFiles::halted(proof_options, program.entry_point, committed_bytes).preprocessed(),
    );

    #[cfg(feature = "instruments")]
    drop(__sp);
    #[cfg(feature = "instruments")]
    let air_elapsed = phase_start.elapsed();
    #[cfg(feature = "instruments")]
    let heap_after_air = stark::instruments::heap_bytes();

    let runtime_page_ranges = traces.runtime_page_ranges();

    let num_private_input_pages = traces
        .page_configs
        .iter()
        .filter(|c| c.is_private_input)
        .count();

    // Bind the full statement (program, public output, table layout) into the
    // Fiat-Shamir transcript so every challenge depends on it.
    let mut transcript = crate::hash_pin::block_transcript(&[]);
    absorb_statement(
        &mut transcript,
        StatementKind::Monolithic,
        elf_bytes,
        &traces.public_output_bytes,
        &table_counts,
        num_private_input_pages,
        &runtime_page_ranges,
        proof_options.fri_final_poly_log_degree,
    );

    // Phase 4: Prove (multi_prove)
    #[cfg(feature = "instruments")]
    let __sp = stark::instruments::span("proving");
    let pairs = airs.air_trace_pairs(&mut traces);
    // ★ The block path's PIN, not `stark`'s default alias — the monolithic
    // production prove, the twin of the batched one in `continuation.rs`.
    let proof = crate::hash_pin::BlockProver::multi_prove(
        pairs,
        &mut transcript,
        stark::residency_mode::ResidencyMode::Retain,
    )
    .map_err(|e| Error::Prover(format!("{e:?}")))?;
    #[cfg(feature = "instruments")]
    drop(__sp);

    #[cfg(feature = "instruments")]
    {
        instruments::print_report(
            execute_elapsed,
            trace_build_elapsed,
            air_elapsed,
            total_start.elapsed(),
            &stark::instruments::ProveHeapProfile {
                before: heap_before,
                after_execute: heap_after_execute,
                after_trace_build: heap_after_trace,
                after_air: heap_after_air,
            },
        );
        // Accurate wall-clock span tree (the trustworthy per-step breakdown).
        drop(__root);
        let spans = stark::instruments::take_timeline();
        print!("{}", stark::instruments::format_timeline(&spans));
        if let Ok(path) = std::env::var("LAMBDA_VM_TIMELINE_JSON") {
            let _ = std::fs::write(&path, stark::instruments::timeline_json(&spans));
            println!("[timeline] wrote {path}");
        }
    }

    Ok(VmProof {
        proof,
        runtime_page_ranges,
        table_counts,
        public_output: traces.public_output_bytes.clone(),
        num_private_input_pages,
    })
}

/// Verify a proof produced by [`prove`] using default proof options.
///
/// Uses [`GoldilocksCubicProofOptions::with_blowup(2)`] for verification.
/// `runtime_page_ranges` from the proof are hints — preprocessed commitments
/// bind the verifier to the correct page layout.
pub fn verify(vm_proof: &VmProof, elf_bytes: &[u8]) -> Result<bool, Error> {
    verify_with_options(
        vm_proof,
        elf_bytes,
        &GoldilocksCubicProofOptions::with_blowup(2)
            .map(security_posture::stark_options)
            .expect("blowup=2 is always valid"),
        None,
        None,
    )
}

/// Verify a proof with caller-specified proof options.
///
/// The verifier enforces its own `proof_options` (security parameters),
/// ignoring the options embedded in the proof bundle. This prevents a
/// malicious prover from weakening the security level.
///
/// `decode_commitment`/`page_commitments`, when `Some`, are used directly
/// (skipping the in-verifier FFT + Merkle build) for the DECODE root and any
/// ELF-data page matching by `page_base`; `None` or unmatched pages recompute
/// from the ELF, and zero-init pages always use the shared compile-time
/// constant. Callers (e.g. the recursion guest) supply these to avoid the
/// in-VM recompute cost.
///
/// Trust model: a supplied root is used verbatim — this function does NOT
/// check it against `elf_bytes`. If it is a caller constant (from the compiled
/// binary), a wrong value is rejected (it mismatches the proof's precomputed
/// root or diverges Fiat-Shamir). If it is prover-supplied (e.g. the recursion
/// guest's private input), a consistent mismatched root is NOT rejected here;
/// the caller must bind identity externally (the recursion pipeline commits
/// `recursion::program_id` and the consumer checks it via
/// `recursion::check_attestation`).
pub fn verify_with_options(
    vm_proof: &VmProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    decode_commitment: Option<Commitment>,
    page_commitments: Option<&[(u64, Commitment)]>,
) -> Result<bool, Error> {
    let program = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let elf_digest = statement::elf_digest(elf_bytes);
    verify_prepared(
        vm_proof,
        &program,
        &elf_digest,
        proof_options,
        decode_commitment,
        page_commitments,
    )
}

/// [`verify_with_options`] with the ELF already parsed and digested. Callers
/// that need the parsed ELF or the digest for other purposes reuse them — the
/// recursion attestation (`recursion::verify_and_attest_blob`) shares one
/// `Elf::load` and one full-ELF Keccak between verification and the
/// `program_id` fold, which matters in-guest where both are expensive.
pub(crate) fn verify_prepared(
    vm_proof: &VmProof,
    program: &Elf,
    elf_digest: &[u8; 32],
    proof_options: &ProofOptions,
    decode_commitment: Option<Commitment>,
    page_commitments: Option<&[(u64, Commitment)]>,
) -> Result<bool, Error> {
    verify_proof_parts(
        MultiProofView::Owned(&vm_proof.proof),
        &vm_proof.table_counts,
        &vm_proof.runtime_page_ranges,
        vm_proof.num_private_input_pages,
        &vm_proof.public_output,
        program,
        elf_digest,
        proof_options,
        decode_commitment,
        page_commitments,
    )
}

/// The single VM-proof verification implementation, given the proof's
/// metadata fields plus an already-parsed ELF and its digest. Both
/// [`verify_prepared`] (owned proof) and [`verify_recursion_blob`] (guest
/// blob, zero-copy) funnel here, passing a [`MultiProofView`] over their
/// respective (owned or archived) proof data — no serialization, no
/// duplicated verification logic, and no repeated `Elf::load`/digest.
#[allow(clippy::too_many_arguments)]
fn verify_proof_parts(
    proofs: MultiProofView<'_, F, E, ()>,
    table_counts: &TableCounts,
    runtime_page_ranges: &[RuntimePageRange],
    num_private_input_pages: usize,
    public_output: &[u8],
    program: &Elf,
    elf_digest: &[u8; 32],
    proof_options: &ProofOptions,
    decode_commitment: Option<Commitment>,
    page_commitments: Option<&[(u64, Commitment)]>,
) -> Result<bool, Error> {
    // Validate table_counts before constructing AIRs. A zero count is legitimate
    // for every chip but CPU and MEMW_R — what keeps it honest is the LogUp bus,
    // not this call (see `TableCounts::validate`). This rejects the two counts
    // whose absence describes no execution at all, and the accelerator shapes no
    // prover can produce.
    table_counts.validate()?;

    // Bound num_private_input_pages before allocating PageConfigs — the tight honest
    // max, shared with the continuation verifier (see `page::max_private_input_pages`).
    {
        let max_pages = crate::tables::page::max_private_input_pages();
        if num_private_input_pages > max_pages {
            return Err(Error::InvalidTableCounts(format!(
                "num_private_input_pages ({num_private_input_pages}) exceeds max ({max_pages})",
            )));
        }
    }

    // `proofs.len()` is the cap: every page config needs its own sub-proof, so a
    // layout wanting more pages than the proof carries can never verify. Passing it
    // here makes the rejection happen before the configs are allocated — the
    // `expected_proof_count` check below runs too late to stop a `count: u64::MAX`
    // range from exhausting memory first.
    let page_configs = Traces::page_configs_from_elf_and_runtime(
        program,
        runtime_page_ranges,
        num_private_input_pages,
        proofs.len(),
    )?;

    // Cross-check: table_counts must match the number of sub-proofs.
    // FIXED_TABLE_COUNT always-present tables, plus page tables.
    let Some(expected_proof_count) = table_counts
        .total()
        .and_then(|t| t.checked_add(FIXED_TABLE_COUNT))
        .and_then(|t| t.checked_add(page_configs.len()))
    else {
        return Err(Error::InvalidTableCounts(
            "declared table counts overflow usize".to_string(),
        ));
    };
    if expected_proof_count != proofs.len() {
        return Err(Error::InvalidTableCounts(format!(
            "table_counts total ({}) + {FIXED_TABLE_COUNT} fixed + {} pages = {}, but proof contains {} sub-proofs",
            expected_proof_count - FIXED_TABLE_COUNT - page_configs.len(),
            page_configs.len(),
            expected_proof_count,
            proofs.len(),
        )));
    }

    // The final register file is verifier-known: pinning it ends the PC chain on
    // `pc = 1` (see `register::halted_fini`). x254 is a u32 byte count, so a longer
    // public output cannot be honest.
    let Ok(committed_bytes) = u32::try_from(public_output.len()) else {
        return Ok(false);
    };
    // The CPU heights fix every CPU timestamp (preprocessed TIMESTAMP plus a
    // per-table base) and the final PC timestamp, so they must respect the
    // per-epoch row bound before they size anything.
    let cpu_heights = cpu_heights_from_proofs(proofs, table_counts, true).ok_or_else(|| {
        Error::InvalidTableCounts("proof has fewer sub-proofs than CPU tables".to_string())
    })?;
    tables::cpu::validate_heights(&cpu_heights)?;

    let airs = VmAirs::new(
        program,
        proof_options,
        false,
        &page_configs,
        table_counts,
        &cpu_heights,
        decode_commitment,
        true,
        page_commitments,
        RegisterFiles::halted(proof_options, program.entry_point, committed_bytes).preprocessed(),
    );
    // The CPU heights were read at `cpu_proof_start`: the tables must be there.
    airs.check_cpu_position(table_counts)?;

    // Recompute the COMMIT output bus offset from the public output.
    // If public_output was tampered, the recomputed offset won't match the
    // actual bus total in the proof, and multi_verify will reject.
    let air_refs = airs.air_refs();

    // Bind the statement into the verifier's transcript. A tampered statement
    // field makes this diverge from the prover's transcript state, so every
    // derived challenge differs and verification rejects.
    let mut transcript = crate::hash_pin::block_transcript(&[]);
    absorb_statement_with_digest(
        &mut transcript,
        StatementKind::Monolithic,
        elf_digest,
        public_output,
        table_counts,
        num_private_input_pages,
        runtime_page_ranges,
        proof_options.fri_final_poly_log_degree,
    );

    // Fork the post-absorb state: the replay helper advances through Phase A
    // independently of the multi_verify transcript, but both must start from
    // the same statement-bound state.
    let mut transcript_for_replay = transcript.clone();
    let expected_bus_balance = match compute_expected_commit_bus_balance_view(
        &air_refs,
        proofs,
        public_output,
        // Monolithic proof: commits are indexed from 0.
        0,
        &mut transcript_for_replay,
    ) {
        Some(balance) => balance,
        None => return Ok(false),
    };

    stark::profile_markers::step_marker::<{ stark::profile_markers::STEP_AIRS_AND_BUS_BALANCE_DONE }>(
    );

    Ok(crate::hash_pin::BlockVerifier::multi_verify_views(
        &air_refs,
        proofs,
        &mut transcript,
        &expected_bus_balance,
    ))
}

/// Prove and verify in one call (convenience).
pub fn prove_and_verify(elf_bytes: &[u8]) -> Result<bool, Error> {
    let vm_proof = prove(elf_bytes)?;
    verify(&vm_proof, elf_bytes)
}
