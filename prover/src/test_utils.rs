//! Shared AIR and trace utilities.
//!
//! This module contains common helper functions used across:
//! - The tests under `src/tests/`
//!
//! Functions include:
//! - ELF execution helpers
//! - Lookup collection from executor logs
//! - Minimal trace generation for testing
//!
//! The table AIR constructors live in [`crate::table_airs`]; they are re-exported
//! here for the tests.

use std::path::PathBuf;

use crypto::fiat_shamir::is_transcript::IsStarkTranscript;
use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::instruction::decoding::Instruction;
use executor::vm::logs::Log;
use executor::vm::memory::U64HashMap;
use stark::constraints::builder::{ConstraintSet, EmptyConstraints};
use stark::debug::validate_trace;
use stark::domain::Domain;
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, NullBoundaryConstraintBuilder,
};
use stark::proof::options::ProofOptions;
use stark::proof::stark::MultiProof;
use stark::prover::{IsStarkProver, ProvingError};
use stark::trace::TraceTable;
use stark::traits::AIR;

use crate::tables::bitwise::BitwiseOperation;
use crate::tables::cpu::CpuOperation;
use crate::tables::decode::DecodeTable;
use crate::tables::types::BusId;

pub use crate::table_airs::*;

type GoldilocksPair<'a, PI> = (
    &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = PI>,
    &'a mut TraceTable<F, E>,
    &'a PI,
);

pub fn multi_prove_ram<PI>(
    air_trace_pairs: Vec<GoldilocksPair<'_, PI>>,
    transcript: &mut (impl IsStarkTranscript<E, F> + Clone + Send),
) -> Result<MultiProof<F, E, PI>, ProvingError>
where
    PI: Send + Sync + Clone,
{
    stark::prover::Prover::<F, E, PI>::multi_prove(
        air_trace_pairs,
        transcript,
        stark::residency_mode::ResidencyMode::Retain,
    )
}

// =============================================================================
// Soundness regression helpers (negative AIR tests)
// =============================================================================

/// Build a bus-less AIR carrying only the given in-chip transition constraints.
/// With zero bus interactions, `AirWithBuses::new` appends no LogUp constraints
/// and allocates no aux columns, so `validate_trace` evaluates exactly the chip's
/// transition constraints over a main-only trace.
pub fn busless_air<CS: ConstraintSet<F, E> + 'static>(
    num_columns: usize,
    constraint_set: CS,
) -> VmAir {
    Box::new(
        AirWithBuses::<_, _, NullBoundaryConstraintBuilder, (), _>::new(
            num_columns,
            AuxiliaryTraceBuildData {
                interactions: vec![],
            },
            &ProofOptions::default_test_options(),
            1,
            constraint_set,
        ),
    )
}

/// Run `validate_trace` for a bus-less chip AIR over a main-only trace.
/// Returns `true` iff every transition constraint holds on every row.
pub fn validate_busless(air: &VmAir, trace: &TraceTable<F, E>) -> bool {
    let domain = Domain::new(air.as_ref(), trace.num_rows());
    validate_trace(air.as_ref(), &(), trace, &domain, &[], None)
}

/// Number of transition constraints a production builder registers on top of its
/// bus constraints, as a delta against a bus-only AIR with the same interactions
/// but no in-chip constraints. Isolates the in-chip count even though
/// `AirWithBuses::new` also appends LogUp constraints, so a plain count cannot.
pub fn in_chip_constraint_count(
    wired: usize,
    num_columns: usize,
    buses: Vec<BusInteraction>,
) -> usize {
    let bus_only = AirWithBuses::<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints>::new(
        num_columns,
        AuxiliaryTraceBuildData {
            interactions: buses,
        },
        &ProofOptions::default_test_options(),
        1,
        EmptyConstraints,
    )
    .num_transition_constraints();
    wired
        .checked_sub(bus_only)
        .expect("wired (in-chip + bus constraints) must be >= bus-only constraint count")
}

/// Collect the `start_column`s of every `IS_HALFWORD` sender in `interactions`.
/// Used to assert input/operand half-limbs are range-checked. Scope: only
/// single-column `Packed` senders (which is how every current IS_HALFWORD sender is
/// declared); it does not inspect `Linear` senders or sender multiplicities.
pub fn is_halfword_sender_columns(interactions: &[BusInteraction]) -> Vec<usize> {
    let id: u64 = BusId::IsHalfword.into();
    interactions
        .iter()
        .filter(|i| i.is_sender && i.bus_id == id)
        .flat_map(|i| {
            i.values.iter().filter_map(|v| match v {
                BusValue::Packed { start_column, .. } => Some(*start_column),
                BusValue::Linear(_) => None,
            })
        })
        .collect()
}

// =============================================================================
// REGISTER Commitment Helpers
// =============================================================================

/// REGISTER commitment for a monolithic proof of `elf` that committed
/// `public_output`: FINI pinned to the halted state, as the production prover and
/// verifier build it.
#[cfg(test)]
pub(crate) fn halted_register_commitment(
    _options: &ProofOptions,
    elf: &Elf,
    public_output: &[u8],
) -> crate::RegisterFiles {
    let committed_bytes = u32::try_from(public_output.len()).expect("public output fits in u32");
    crate::RegisterFiles::halted(elf.entry_point, committed_bytes)
}

// =============================================================================
// ELF Execution Helpers
// =============================================================================

/// Returns the raw ELF bytes for an assembly test program.
pub fn asm_elf_bytes(name: &str) -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .expect("Failed to get workspace root from CARGO_MANIFEST_DIR");

    let path = workspace_root
        .join("executor")
        .join("program_artifacts")
        .join("asm")
        .join(format!("{}.elf", name));

    std::fs::read(&path).unwrap_or_else(|_| {
        panic!(
            "Failed to read ELF: {} — the .elf artifacts are gitignored; run \
             `make compile-programs-asm` first",
            path.display()
        )
    })
}

/// Helper to run an ELF from the program_artifacts directory.
///
/// Returns the ELF, execution logs, and instruction map.
pub fn run_asm_elf(name: &str) -> (Elf, Vec<Log>, U64HashMap<Instruction>) {
    let elf_data = asm_elf_bytes(name);
    let elf = Elf::load(&elf_data).expect("Failed to load ELF");
    let executor = Executor::new(&elf, vec![]).expect("Failed to create executor");
    let result = executor.run().expect("Failed to run program");
    (elf, result.logs, result.instructions)
}

/// The tables of a whole run, built by the windowed builder as one window (the
/// word memory format, in-row registers): what a test that reads or tampers
/// with one run's tables builds them with.
#[cfg(test)]
pub(crate) fn whole_run_traces(
    program: &Elf,
    logs: &[Log],
    max_rows: &crate::tables::MaxRowsConfig,
) -> Result<crate::tables::trace_builder::Traces, crate::Error> {
    crate::tables::trace_builder::WindowedTraceBuilder::new(program, &[], max_rows)?.finish(logs)
}

/// The AIR set of `program`'s word-format trace set `traces`, as the block
/// prover builds it: [`word_airs`] of the set's counts, CPU heights, output
/// and pages. What a test pairs a word trace set's tables with.
#[cfg(test)]
pub(crate) fn word_trace_airs(
    program: &Elf,
    opts: &ProofOptions,
    traces: &crate::tables::trace_builder::Traces,
) -> crate::VmAirs {
    word_airs(
        program,
        opts,
        &traces.table_counts(),
        crate::cpu_heights_from_traces(traces),
        &traces.public_output_bytes,
        traces.word_counts(),
        &traces.page_configs,
        &traces.call_counts(),
    )
}

/// The block prover's AIR set ([`crate::block_airs`] under the in-row
/// register format, KECCAK_RND's full byte checks and ECDAS's byte relations)
/// of a word-format run of `program`: the tables [`crate::VmAirs::new`]
/// builds for `table_counts` and `cpu_heights`, a PAGE_W table a page of
/// `page_configs`, `word_counts` tables of each word family and the call
/// tables `call_counts` states ([`crate::tables::trace_builder::Traces::call_counts`]).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn word_airs(
    program: &Elf,
    opts: &ProofOptions,
    table_counts: &crate::TableCounts,
    cpu_heights: Vec<usize>,
    public_output: &[u8],
    word_counts: [usize; 7],
    page_configs: &[crate::tables::page::PageConfig],
    call_counts: &[[u64; 2]],
) -> crate::VmAirs {
    let inputs = crate::BlockAirInputs::new(opts, program, cpu_heights, public_output)
        .expect("the block's inputs");
    let mut airs = crate::block_airs(
        program,
        opts,
        table_counts,
        &inputs,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
        crate::tables::register::RegisterFormat::InRow,
        crate::tables::ecdas::EcdasForm::Bytes,
    );
    airs.with_word_memory_at(opts, word_counts, page_configs, 0)
        .expect("the word tables");
    let calls = crate::call_tables::call_tables_of(call_counts).expect("the call tables");
    airs.with_call_tables(opts, &calls)
        .expect("the call tables' AIRs");
    airs
}

// =============================================================================
// Lookup Collection Functions
// =============================================================================

/// Collect bitwise lookups from executor logs for minimal table generation.
pub fn collect_bitwise_ops_from_logs(
    logs: &[Log],
    instructions: &U64HashMap<Instruction>,
) -> Vec<BitwiseOperation> {
    let decode = DecodeTable::from_instructions(instructions);
    logs.iter()
        .enumerate()
        .flat_map(|(i, log)| {
            let row = decode.row(log.current_pc).unwrap();
            let op = CpuOperation::from_log(log, (i as u64) * 4, decode.entry(row), row);
            decode.op(&op).collect_bitwise_ops()
        })
        .collect()
}

/// A production AIR behind the common trait object, paired with its label.
pub type LabeledAir = (
    &'static str,
    Box<dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>>,
);

/// The page base used wherever a test needs a concrete GLOBAL_MEMORY AIR.
///
/// See [`production_airs`] on why a base has to be pinned at all.
pub const PAGE_TEST_BASE: u64 = 0x1000;

/// The epoch label used wherever a test needs a concrete L2G AIR. A 1-based fini
/// epoch — `l2g_memory_air` debug-asserts `>= 1`.
pub const EPOCH_TEST_LABEL: u64 = 1;

/// Every production table AIR, constructed and boxed behind the common trait
/// object.
///
/// AIR-construction only — no ELF, no program execution — so this runs
/// anywhere. There is no ELF-free registry to iterate instead (`VmAirs::n` needs
/// a real ELF plus preprocessed-commitment builds, and omits zero-count tables),
/// so this list is hand-maintained — but exactly once. It previously existed as
/// three hand-copied per-suite lists, and all three shared the same blind spot:
/// the continuation-only tables at the end were in none of them.
///
/// # This list includes the CONTINUATION tables
///
/// The last three come from `crate::continuation` and appear in no monolithic
/// proof. They are not optional extras: a continuation proof is what the
/// recursion path actually verifies, so a per-table sweep that stops at the
/// monolithic 23 is complete for a proof shape we do not care about.
///
/// # Three of these AIRs are PARAMETERIZED
///
/// `GLOBAL_MEMORY` folds a `page_base` into constant bus terms; the two `L2G`
/// tables fold an `epoch_label` into constant terms
/// (`BusValue::constant(epoch_label)` and `LinearTerm::Constant(epoch_label-1)`
/// respectively). Those constants reach the captured IR, so each of these
/// three has a DIFFERENT constraint program per parameter value — there is no
/// single "the GLOBAL_MEMORY program". This list pins one value each
/// ([`PAGE_TEST_BASE`], [`EPOCH_TEST_LABEL`]) so the per-table suites have
/// something concrete to check; anything reasoning about a whole continuation
/// proof must account for one program per distinct base and per distinct epoch.
/// `constraint_artifact_tests::parameterized_airs_vary_per_parameter_value`
/// characterizes exactly how they differ.
pub fn production_airs(proof_options: &ProofOptions) -> Vec<LabeledAir> {
    vec![
        ("CPU", Box::new(create_cpu_air(proof_options, 0))),
        ("BITWISE", Box::new(create_bitwise_air(proof_options))),
        ("LT", Box::new(create_lt_air(proof_options))),
        ("SHIFT", Box::new(create_shift_air(proof_options))),
        ("EQ", Box::new(create_eq_air(proof_options))),
        ("BYTEWISE", Box::new(create_bytewise_air(proof_options))),
        ("CPU32", Box::new(create_cpu32_air(proof_options))),
        ("MEMW_R", Box::new(create_memw_register_air(proof_options))),
        ("DECODE", Box::new(create_decode_air(proof_options))),
        ("MUL", Box::new(create_mul_air(proof_options))),
        ("DVRM", Box::new(create_dvrm_air(proof_options))),
        ("BRANCH", Box::new(create_branch_air(proof_options))),
        ("HALT", Box::new(create_halt_air(proof_options))),
        ("COPY", Box::new(create_copy_air(proof_options))),
        ("REGISTER", Box::new(create_register_air(proof_options, 0))),
        ("KECCAK", Box::new(create_keccak_air(proof_options))),
        ("KECCAK_RND", Box::new(create_keccak_rnd_air(proof_options))),
        ("KECCAK_RC", Box::new(create_keccak_rc_air(proof_options))),
        ("ECSM", Box::new(create_ecsm_air(proof_options))),
        ("ECDAS", Box::new(create_ecdas_air(proof_options))),
        ("HINT", Box::new(create_hint_air(proof_options))),
        ("ECREC", Box::new(create_ecrec_air(proof_options))),
        ("IS_WH", Box::new(create_is_wh_air(proof_options))),
        // ---- continuation-only tables (no monolithic proof contains these) ----
        (
            "L2G_GLOBAL",
            Box::new(crate::epoch_air_fixtures::l2g_global_air(
                proof_options,
                EPOCH_TEST_LABEL,
            )),
        ),
        (
            "L2G_MEMORY",
            Box::new(crate::epoch_air_fixtures::l2g_memory_air(
                proof_options,
                EPOCH_TEST_LABEL,
            )),
        ),
        (
            "GLOBAL_MEMORY",
            Box::new(create_global_memory_air(proof_options, PAGE_TEST_BASE)),
        ),
    ]
}

/// Create the GLOBAL_MEMORY AIR for one page, as a continuation proof would.
///
/// The preprocessed commitment is supplied rather than recomputed: it is a
/// blowup-dependent Merkle root over the page's genesis values, and it is NOT
/// part of the constraint artifact (the verifier gets it through the existing
/// static-commitment mechanism). Recomputing it here would cost an FFT plus a
/// Merkle build per call and change nothing any IR suite looks at.
pub fn create_global_memory_air(
    proof_options: &ProofOptions,
    page_base: u64,
) -> ConcreteVmAir<EmptyConstraints> {
    let config = crate::tables::page::PageConfig::zero_init(page_base);
    crate::epoch_air_fixtures::global_memory_air(proof_options, &config, Some([0u8; 32]))
}

/// The number of production table AIRs [`production_airs`] yields: 23 monolithic
/// plus 3 continuation-only.
///
/// Every suite that iterates the list asserts against this. That assert is the
/// point: the list is hand-maintained, so without it a table added to
/// `table_airs` or to `continuation.rs` and forgotten here escapes every
/// per-table suite at once and silently — which is exactly what happened to the
/// three continuation tables. Bump it deliberately when a table is genuinely
/// added or removed.
pub const NUM_PRODUCTION_AIRS: usize = 26;

/// TEST-ONLY: the environment word a test's own process carries, the name of
/// the one test it runs ([`run_test_alone`]).
#[cfg(test)]
pub(crate) const OWN_PROCESS_ENV: &str = "LAMBDA_VM_TEST_OWN_PROCESS";

/// TEST-ONLY: runs the ignored test `name` (its path in this crate's tests)
/// alone in a process of its own: this test binary, `--exact --ignored
/// --nocapture --test-threads=1`, with [`OWN_PROCESS_ENV`] set to `name`.
/// Returns whether it passed and its output. For a test that moves state the
/// whole process shares (a fault switch every walker reads, a log every prove
/// resets), so that it neither leaks it into the tests running beside it nor
/// takes theirs.
#[cfg(test)]
pub(crate) fn run_test_alone(name: &str) -> (bool, String) {
    let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
        .args([
            "--exact",
            name,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(OWN_PROCESS_ENV, name)
        .output()
        .expect("the test binary runs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (
        out.status.success() && text.contains("test result: ok. 1 passed"),
        text,
    )
}

/// TEST-ONLY: asserts this process is `name`'s own ([`run_test_alone`]), so
/// the state it moves reaches no other test.
#[cfg(test)]
pub(crate) fn assert_own_process(name: &str) {
    assert_eq!(
        std::env::var(OWN_PROCESS_ENV).as_deref(),
        Ok(name),
        "{name} runs in a process of its own (`test_utils::run_test_alone`)"
    );
}
