//! Shared AIR and trace utilities.
//!
//! This module contains common helper functions used across:
//! - Integration tests (`src/tests/prove_elfs_tests.rs`)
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

use crate::tables::bitwise::{BitwiseOperation, BitwiseOperationType, cols as bitwise_cols};
use crate::tables::cpu::CpuOperation;
use crate::tables::decode::DecodeTable;
use crate::tables::lt::LtOperation;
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

/// REGISTER commitment matching `traces`: INIT `init` and FINI as the REGISTER
/// trace holds it. This is what a prover commits for its own trace (a non-final
/// continuation epoch does it honestly; a forged run gets a root the halted
/// verifier does not recompute).
#[cfg(test)]
pub(crate) fn trace_register_commitment(
    _options: &ProofOptions,
    init: &[u32],
    traces: &crate::tables::trace_builder::Traces,
) -> crate::RegisterFiles {
    let fini = crate::tables::register::fini_from_trace(&traces.register);
    crate::RegisterFiles::new(init.to_vec(), fini)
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

/// Collect LT lookups from executor logs.
///
/// For each instruction that triggers an SLT or BLT operation, creates an LtOperation
/// with the arg1, arg2, and signed values.
pub fn collect_lt_lookups_from_logs(
    logs: &[Log],
    instructions: &U64HashMap<Instruction>,
) -> Vec<LtOperation> {
    use executor::vm::instruction::decoding::{ArithOp, Comparison};

    let mut lookups = Vec::new();

    for log in logs {
        let instruction = *instructions.get(&log.current_pc).unwrap();

        let is_slt = matches!(
            &instruction,
            Instruction::Arith {
                op: ArithOp::SetLessThan,
                ..
            } | Instruction::Arith {
                op: ArithOp::SetLessThanU,
                ..
            } | Instruction::ArithImm {
                op: ArithOp::SetLessThan,
                ..
            } | Instruction::ArithImm {
                op: ArithOp::SetLessThanU,
                ..
            } | Instruction::ArithW {
                op: ArithOp::SetLessThan,
                ..
            } | Instruction::ArithW {
                op: ArithOp::SetLessThanU,
                ..
            } | Instruction::ArithImmW {
                op: ArithOp::SetLessThan,
                ..
            } | Instruction::ArithImmW {
                op: ArithOp::SetLessThanU,
                ..
            }
        );

        let is_blt = matches!(
            &instruction,
            Instruction::Branch {
                cond: Comparison::LessThan,
                ..
            } | Instruction::Branch {
                cond: Comparison::LessThanUnsigned,
                ..
            } | Instruction::Branch {
                cond: Comparison::GreaterOrEqual,
                ..
            } | Instruction::Branch {
                cond: Comparison::GreaterOrEqualUnsigned,
                ..
            }
        );

        if is_slt || is_blt {
            let signed = matches!(
                &instruction,
                Instruction::Arith {
                    op: ArithOp::SetLessThan,
                    ..
                } | Instruction::ArithImm {
                    op: ArithOp::SetLessThan,
                    ..
                } | Instruction::ArithW {
                    op: ArithOp::SetLessThan,
                    ..
                } | Instruction::ArithImmW {
                    op: ArithOp::SetLessThan,
                    ..
                } | Instruction::Branch {
                    cond: Comparison::LessThan,
                    ..
                } | Instruction::Branch {
                    cond: Comparison::GreaterOrEqual,
                    ..
                }
            );

            let arg1 = log.src1_val;
            let arg2 = match &instruction {
                Instruction::ArithImm { imm, .. } | Instruction::ArithImmW { imm, .. } => {
                    *imm as i64 as u64
                }
                _ => log.src2_val,
            };

            lookups.push(LtOperation::new(arg1, arg2, signed));
        }
    }

    lookups
}

/// Collect LOAD operations from executor logs.
///
/// Creates LoadOperation objects for each Load instruction in the logs.
pub fn collect_load_ops_from_logs(
    logs: &[Log],
    instructions: &U64HashMap<Instruction>,
) -> Vec<crate::tables::load::LoadOperation> {
    use executor::vm::instruction::decoding::LoadStoreWidth;

    let mut load_ops = Vec::new();

    for log in logs {
        let instruction = *instructions.get(&log.current_pc).unwrap();

        if let Instruction::Load { width, .. } = instruction {
            let base_address = log.src1_val.wrapping_add(match instruction {
                Instruction::Load { offset, .. } => offset as i64 as u64,
                _ => 0,
            });

            let (byte_count, signed) = match width {
                LoadStoreWidth::Byte => (1, true),
                LoadStoreWidth::ByteUnsigned => (1, false),
                LoadStoreWidth::Half => (2, true),
                LoadStoreWidth::HalfUnsigned => (2, false),
                LoadStoreWidth::Word => (4, true),
                LoadStoreWidth::WordUnsigned => (4, false),
                LoadStoreWidth::DoubleWord => (8, false),
            };

            let loaded_value = log.dst_val;

            // Extract individual bytes from loaded value
            let mut res_bytes = [0u8; 8];
            for (j, byte) in res_bytes.iter_mut().take(byte_count).enumerate() {
                *byte = (loaded_value >> (j * 8)) as u8;
            }

            // Sign/zero extend the upper bytes
            if byte_count < 8 {
                let msb = res_bytes[byte_count - 1];
                let sign_bit = (msb >> 7) & 1;
                let fill = if signed && sign_bit == 1 { 0xFF } else { 0 };
                for byte in res_bytes.iter_mut().skip(byte_count) {
                    *byte = fill;
                }
            }

            // Use a dummy timestamp (not used for bitwise lookups)
            let timestamp = 0;

            load_ops.push(crate::tables::load::LoadOperation::new(
                base_address,
                timestamp,
                byte_count as u8,
                signed,
                res_bytes,
            ));
        }
    }

    load_ops
}

/// Collect bitwise lookups from LT operations (MSB16 and IS_HALFWORD).
///
/// The LT table sends:
/// - MSB16 lookups (×2 per row: for lhs_msb and rhs_msb)
/// - IS_HALFWORD lookups (×6 per row: ×4 for lhs_sub_rhs, ×1 for lhs[1], ×1 for rhs[1])
pub fn collect_bitwise_ops_from_lt(lt_ops: &[LtOperation]) -> Vec<BitwiseOperation> {
    let mut lookups = Vec::new();

    for op in lt_ops {
        // MSB16 for lhs_msb (bits 48-63 of lhs)
        let lhs_2 = ((op.lhs >> 48) & 0xFFFF) as u16;
        lookups.push(BitwiseOperation::halfword(
            BitwiseOperationType::Msb16,
            (lhs_2 & 0xFF) as u8,
            ((lhs_2 >> 8) & 0xFF) as u8,
        ));

        // MSB16 for rhs_msb (bits 48-63 of rhs)
        let rhs_2 = ((op.rhs >> 48) & 0xFFFF) as u16;
        lookups.push(BitwiseOperation::halfword(
            BitwiseOperationType::Msb16,
            (rhs_2 & 0xFF) as u8,
            ((rhs_2 >> 8) & 0xFF) as u8,
        ));

        // IS_HALFWORD for lhs_sub_rhs (4 halfwords)
        let lhs_sub_rhs = op.lhs.wrapping_sub(op.rhs);
        for shift in [0, 16, 32, 48] {
            let half = ((lhs_sub_rhs >> shift) & 0xFFFF) as u16;
            lookups.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                ((half >> 8) & 0xFF) as u8,
            ));
        }

        // IS_HALFWORD for lhs[1] (bits 32-47 of lhs)
        let lhs_1 = ((op.lhs >> 32) & 0xFFFF) as u16;
        lookups.push(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (lhs_1 & 0xFF) as u8,
            ((lhs_1 >> 8) & 0xFF) as u8,
        ));

        // IS_HALFWORD for rhs[1] (bits 32-47 of rhs)
        let rhs_1 = ((op.rhs >> 32) & 0xFFFF) as u16;
        lookups.push(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (rhs_1 & 0xFF) as u8,
            ((rhs_1 >> 8) & 0xFF) as u8,
        ));
    }

    lookups
}

/// Collect bitwise lookups from LOAD operations.
///
/// The LOAD table sends MSB8 lookups for sign bit extraction:
/// - read1: MSB8[res[0]] -> sign_bit
/// - read2: MSB8[res[1]] -> sign_bit
/// - read4: MSB8[res[3]] -> sign_bit
/// - read8: no MSB8 lookup (all 8 bytes are used)
pub fn collect_bitwise_ops_from_load(
    load_ops: &[crate::tables::load::LoadOperation],
) -> Vec<BitwiseOperation> {
    load_ops
        .iter()
        .flat_map(|op| op.collect_bitwise_ops())
        .collect()
}

// =============================================================================
// Minimal Trace Generation (for testing/benchmarking only)
// =============================================================================

/// Generate a minimal bitwise trace containing only the rows needed for the given lookups.
///
/// This is much faster than the full 2^20 row table for benchmarking/testing.
///
/// **WARNING: FOR TESTING/BENCHMARKING ONLY - NOT PRODUCTION SAFE!**
/// The verifier expects the full deterministic 2^20 row public table.
pub fn generate_minimal_bitwise_trace(ops: &[BitwiseOperation]) -> TraceTable<F, E> {
    use std::collections::HashMap;

    // Collect unique (lo_byte, hi_byte, shift) tuples and count multiplicities per lookup type
    let mut row_data: HashMap<(u8, u8, u8), [u64; 10]> = HashMap::new();

    for op in ops {
        let key = (op.x, op.y, op.z);
        let mu_idx = match op.lookup_type {
            BitwiseOperationType::Msb8 => 0,
            BitwiseOperationType::Msb16 => 1,
            BitwiseOperationType::Zero => 2,
            BitwiseOperationType::AreBytes => 3,
            BitwiseOperationType::IsHalf => 4,
            BitwiseOperationType::IsB20 => 5,
            BitwiseOperationType::Hwsl => 6,
            BitwiseOperationType::ByteAluAnd => 7,
            BitwiseOperationType::ByteAluOr => 8,
            BitwiseOperationType::ByteAluXor => 9,
        };
        row_data.entry(key).or_insert([0; 10])[mu_idx] += 1;
    }

    // Need at least 4 rows for FRI, pad to power of 2
    let unique_rows: Vec<_> = row_data.keys().cloned().collect();
    let num_rows = unique_rows.len().max(4).next_power_of_two();

    let mut data = vec![FE::zero(); num_rows * bitwise_cols::NUM_COLUMNS];

    for (row_idx, (x, y, z)) in unique_rows.iter().enumerate() {
        let base = row_idx * bitwise_cols::NUM_COLUMNS;
        let x = *x as u32;
        let y = *y as u32;
        let z = *z as u32;

        // Input columns
        data[base + bitwise_cols::X] = FE::from(x as u64);
        data[base + bitwise_cols::Y] = FE::from(y as u64);
        data[base + bitwise_cols::Z] = FE::from(z as u64);

        // Bitwise operation results
        data[base + bitwise_cols::AND] = FE::from((x & y) as u64);
        data[base + bitwise_cols::OR] = FE::from((x | y) as u64);
        data[base + bitwise_cols::XOR] = FE::from((x ^ y) as u64);

        // MSB extractions
        let msb8 = (x >> 7) & 1;
        let halfword = x + y * 256;
        let msb16 = (halfword >> 15) & 1;
        data[base + bitwise_cols::MSB8] = FE::from(msb8 as u64);
        data[base + bitwise_cols::MSB16] = FE::from(msb16 as u64);

        // Zero check
        let is_zero = if x == 0 && y == 0 { 1u64 } else { 0u64 };
        data[base + bitwise_cols::ZERO] = FE::from(is_zero);

        // Shift operations
        let sll = if z == 0 {
            halfword
        } else {
            (halfword << z) & 0xFFFF
        };
        let sllc = if z == 0 { 0 } else { halfword >> (16 - z) };
        data[base + bitwise_cols::SLL] = FE::from(sll as u64);
        data[base + bitwise_cols::SLLC] = FE::from(sllc as u64);

        // Multiplicity columns
        let mus = &row_data[&(x as u8, y as u8, z as u8)];
        data[base + bitwise_cols::MU_MSB8] = FE::from(mus[0]);
        data[base + bitwise_cols::MU_MSB16] = FE::from(mus[1]);
        data[base + bitwise_cols::MU_ZERO] = FE::from(mus[2]);
        data[base + bitwise_cols::MU_ARE_BYTES] = FE::from(mus[3]);
        data[base + bitwise_cols::MU_IS_HALF] = FE::from(mus[4]);
        data[base + bitwise_cols::MU_IS_B20] = FE::from(mus[5]);
        data[base + bitwise_cols::MU_HWSL] = FE::from(mus[6]);
        data[base + bitwise_cols::MU_BYTE_ALU_AND] = FE::from(mus[7]);
        data[base + bitwise_cols::MU_BYTE_ALU_OR] = FE::from(mus[8]);
        data[base + bitwise_cols::MU_BYTE_ALU_XOR] = FE::from(mus[9]);
    }

    TraceTable::new_main(data, bitwise_cols::NUM_COLUMNS, 1)
}

/// A production AIR behind the common trait object, paired with its label.
pub type LabeledAir = (
    &'static str,
    Box<dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>>,
);

/// The page base used wherever a test needs a concrete PAGE or GLOBAL_MEMORY
/// AIR.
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
/// monolithic 25 is complete for a proof shape we do not care about.
///
/// # Four of these AIRs are PARAMETERIZED
///
/// `PAGE` and `GLOBAL_MEMORY` fold a `page_base` into constant bus terms; the
/// two `L2G` tables fold an `epoch_label` into constant terms
/// (`BusValue::constant(epoch_label)` and `LinearTerm::Constant(epoch_label-1)`
/// respectively). Those constants reach the captured IR, so each of these four
/// has a DIFFERENT constraint program per parameter value — there is no single
/// "the PAGE program". This list pins one value each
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
        ("STORE", Box::new(create_store_air(proof_options))),
        ("CPU32", Box::new(create_cpu32_air(proof_options))),
        ("MEMW", Box::new(create_memw_air(proof_options))),
        ("MEMW_A", Box::new(create_memw_aligned_air(proof_options))),
        ("MEMW_R", Box::new(create_memw_register_air(proof_options))),
        ("LOAD", Box::new(create_load_air(proof_options))),
        ("DECODE", Box::new(create_decode_air(proof_options))),
        ("MUL", Box::new(create_mul_air(proof_options))),
        ("DVRM", Box::new(create_dvrm_air(proof_options))),
        ("BRANCH", Box::new(create_branch_air(proof_options))),
        ("HALT", Box::new(create_halt_air(proof_options))),
        ("COPY", Box::new(create_copy_air(proof_options))),
        (
            "PAGE",
            Box::new(create_page_air(proof_options, PAGE_TEST_BASE)),
        ),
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

/// The number of production table AIRs [`production_airs`] yields: 28 monolithic
/// plus 3 continuation-only.
///
/// Every suite that iterates the list asserts against this. That assert is the
/// point: the list is hand-maintained, so without it a table added to
/// `table_airs` or to `continuation.rs` and forgotten here escapes every
/// per-table suite at once and silently — which is exactly what happened to the
/// three continuation tables. Bump it deliberately when a table is genuinely
/// added or removed.
pub const NUM_PRODUCTION_AIRS: usize = 31;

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
