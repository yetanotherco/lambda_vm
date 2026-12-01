//! Shared utilities for tests and benchmarks.
//!
//! This module contains common helper functions used across:
//! - Integration tests (`src/tests/prove_elfs_tests.rs`)
//! - Benchmarks (`benches/vm_prover_benchmark.rs`)
//!
//! Functions include:
//! - ELF execution helpers
//! - Lookup collection from executor logs
//! - Minimal trace generation for testing
//! - AIR creation helpers

use std::collections::HashMap;
use std::path::PathBuf;

use crypto::fiat_shamir::is_transcript::IsStarkTranscript;
use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::instruction::decoding::Instruction;
use executor::vm::logs::Log;
use executor::vm::memory::U64HashMap;
use math::field::element::FieldElement;
use stark::constraints::builder::{ConstraintSet, EmptyConstraints};
use stark::debug::validate_trace;
use stark::domain::Domain;
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, NullBoundaryConstraintBuilder,
};
use stark::proof::options::{ProofFormat, ProofOptions};
use stark::proof::stark::MultiProof;
use stark::prover::{IsStarkProver, ProvingError};
use stark::trace::TraceTable;
use stark::traits::AIR;

use crate::constraints::cpu::CpuConstraints;
use crate::tables::bitwise::{
    BitwiseOperation, BitwiseOperationType, bus_interactions as bitwise_bus_interactions,
    cols as bitwise_cols,
};
use crate::tables::blake3::{
    Blake3Constraints, bus_interactions as blake3_bus_interactions, cols as blake3_cols,
};
use crate::tables::branch::{
    BranchConstraints, bus_interactions as branch_bus_interactions, cols as branch_cols,
};
use crate::tables::bytewise::{
    bus_interactions as bytewise_bus_interactions, cols as bytewise_cols,
};
use crate::tables::cpu::{
    CpuOperation, bus_interactions as cpu_bus_interactions, cols as cpu_cols,
};
use crate::tables::cpu32::{
    Cpu32Constraints, bus_interactions as cpu32_bus_interactions, cols as cpu32_cols,
};
use crate::tables::decode::{
    DecodeTable, bus_interactions as decode_bus_interactions, cols as decode_cols,
};
use crate::tables::dvrm::{
    DvrmConstraints, bus_interactions as dvrm_bus_interactions, cols as dvrm_cols,
};
use crate::tables::ecdas::{
    EcdasConstraints, bus_interactions as ecdas_bus_interactions, cols as ecdas_cols,
};
use crate::tables::ecrec::{
    EcrecConstraints, bus_interactions as ecrec_bus_interactions, cols as ecrec_cols,
};
use crate::tables::ecsm::{
    EcsmConstraints, bus_interactions as ecsm_bus_interactions, cols as ecsm_cols,
};
use crate::tables::eq::{EqConstraints, bus_interactions as eq_bus_interactions, cols as eq_cols};
use crate::tables::halt::{bus_interactions as halt_bus_interactions, cols as halt_cols};
use crate::tables::hint::{
    HintConstraints, bus_interactions as hint_bus_interactions, cols as hint_cols,
};
use crate::tables::is_wh::{bus_interactions as is_wh_bus_interactions, cols as is_wh_cols};
use crate::tables::keccak::{
    KeccakConstraints, bus_interactions as keccak_bus_interactions, cols as keccak_cols,
};
use crate::tables::keccak_rc::{
    bus_interactions as keccak_rc_bus_interactions, cols as keccak_rc_cols,
};
use crate::tables::keccak_rnd::{KeccakRndConstraints, cols as keccak_rnd_cols};
use crate::tables::load::{
    LoadConstraints, bus_interactions as load_bus_interactions, cols as load_cols,
};
use crate::tables::lt::{
    LtConstraints, LtOperation, bus_interactions as lt_bus_interactions, cols as lt_cols,
};
use crate::tables::memw::{
    MemwConstraints, bus_interactions as memw_bus_interactions, cols as memw_cols,
};
use crate::tables::memw_aligned::{MemwAlignedConstraints, cols as memw_aligned_cols};
use crate::tables::memw_register::{
    MemwRegisterConstraints, bus_interactions as memw_register_bus_interactions,
    cols as memw_register_cols,
};
use crate::tables::mul::{
    MulConstraints, bus_interactions as mul_bus_interactions, cols as mul_cols,
};
use crate::tables::page::{bus_interactions as page_bus_interactions, cols as page_cols};
use crate::tables::register::{
    bus_interactions as register_bus_interactions, cols as register_cols,
};
use crate::tables::shift::{
    ShiftConstraints, bus_interactions as shift_bus_interactions, cols as shift_cols,
};
use crate::tables::store::{
    StoreConstraints, bus_interactions as store_bus_interactions, cols as store_cols,
};
use crate::tables::types::{BusId, GoldilocksExtension, GoldilocksField};

pub type F = GoldilocksField;
pub type E = GoldilocksExtension;
pub type FE = FieldElement<F>;

/// A boxed VM table AIR. Each table's `AirWithBuses<..., XxxConstraints>` is a
/// distinct concrete type now that the constraint set is a type parameter, so
/// the heterogeneous per-table AIRs are stored behind a trait object.
pub type VmAir = Box<dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>>;

/// The concrete `AirWithBuses` for a table with constraint set `CS`. The
/// `create_*_air` helpers return this so callers can still chain the inherent
/// `.with_name` / `.with_preprocessed` builder methods before boxing into a
/// [`VmAir`].
pub type ConcreteVmAir<CS> = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS>;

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
    // ★ The block path's PIN, not `stark`'s default alias. A test helper that
    // proves through the alias while the pin names another hash produces a green
    // suite that means nothing: the prover's recomputed preprocessed root then
    // disagrees with the AIR's and it fails as `PrecomputedCommitmentMismatch`.
    crate::hash_pin::BlockProver::<F, E, PI>::multi_prove(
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
    options: &ProofOptions,
    elf: &Elf,
    public_output: &[u8],
) -> crate::RegisterFiles {
    let committed_bytes = u32::try_from(public_output.len()).expect("public output fits in u32");
    crate::RegisterFiles::halted(options, elf.entry_point, committed_bytes)
}

/// REGISTER commitment matching `traces`: INIT `init` and FINI as the REGISTER
/// trace holds it. This is what a prover commits for its own trace (a non-final
/// continuation epoch does it honestly; a forged run gets a root the halted
/// verifier does not recompute).
#[cfg(test)]
pub(crate) fn trace_register_commitment(
    options: &ProofOptions,
    init: &[u32],
    traces: &crate::tables::trace_builder::Traces,
) -> crate::RegisterFiles {
    let fini = crate::tables::register::fini_from_trace(&traces.register);
    crate::RegisterFiles::new(options, init.to_vec(), fini)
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

// =============================================================================
// AIR Creation Helpers
// =============================================================================

/// Build a boxed `AirWithBuses` for a table from its columns, bus interactions,
/// step size, and single-source [`ConstraintSet`]. The framework appends the
/// LogUp constraints from the interactions; `constraint_set` supplies the
/// base-field (table) constraints (or [`EmptyConstraints`] for pure-lookup
/// tables).
/// Process-wide cache of pre-built, pre-captured AIR prototypes, keyed by
/// `(table name, proof options)`. Constructing an [`AirWithBuses`] runs every
/// constraint body through a MetaBuilder, and its first `constraint_program()`
/// runs them again for the IR capture — for the big tables (ECDAS/ECSM/
/// KECCAK_RND, 16-25K IR nodes) that is by far the dominant cost of building
/// an AIR. Continuation epochs rebuild the full table set per epoch and shard
/// tables build one instance per shard, so without this cache the same walks
/// re-run dozens of times per prove. A prototype is built (and captured) once;
/// every later request clones it — the clone copies the derived metadata and
/// the already-captured IR, never re-running the bodies.
///
/// Key correctness: for a given name the constraint set and bus interactions
/// are a pure function of the table module (PAGE embeds its page base in the
/// name), and `ProofOptions` covers everything else `AirWithBuses::new` reads —
/// ALL of it, the proof `format` included: the AIR carries its options, and the
/// prover and verifier read the proof format from `air.options()`, so an AIR
/// served under another format's key is another format's prover and verifier.
/// [`air_proto_key`] destructures `ProofOptions` without `..`, so a field added
/// to it later does not compile until it is keyed here too.
/// The cached prototype is pristine — `with_name` / `with_preprocessed` apply
/// to the caller's clone only.
fn air_prototype_cache()
-> &'static std::sync::Mutex<HashMap<AirProtoKey, Box<dyn std::any::Any + Send + Sync>>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<AirProtoKey, Box<dyn std::any::Any + Send + Sync>>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

type AirProtoKey = (String, u8, usize, u64, u8, u8, ProofFormat);

fn air_proto_key(name: &str, o: &ProofOptions) -> AirProtoKey {
    // ⛔ No `..`: every field of `ProofOptions` is part of the key. The format
    // was once missing (it was added to `ProofOptions` after this key was
    // written), and the first AIR built in a process then fixed the format of
    // every later AIR of that name — a verifier asked for the default format
    // verified a capped proof with capped AIRs and accepted it.
    let ProofOptions {
        blowup_factor,
        fri_number_of_queries,
        coset_offset,
        grinding_factor,
        fri_final_poly_log_degree,
        format,
    } = o;
    (
        name.to_string(),
        *blowup_factor,
        *fri_number_of_queries,
        *coset_offset,
        *grinding_factor,
        *fri_final_poly_log_degree,
        *format,
    )
}

fn build_air<CS: ConstraintSet<F, E> + Clone + Send + Sync + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    proof_options: &ProofOptions,
    step_size: usize,
    constraint_set: CS,
    name: &str,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS> {
    build_air_maybe_cached(
        num_columns,
        interactions,
        proof_options,
        step_size,
        constraint_set,
        name,
        true,
    )
}

/// [`build_air`], bypassing [`air_prototype_cache`] when `cache` is false. For
/// AIRs whose name embeds a value derived from proof-declared heights, so a
/// verifier fed many proofs cannot grow the never-evicted cache with one entry
/// per distinct value.
fn build_air_maybe_cached<CS: ConstraintSet<F, E> + Clone + Send + Sync + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    proof_options: &ProofOptions,
    step_size: usize,
    constraint_set: CS,
    name: &str,
    cache: bool,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS> {
    type Proto<CS> = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS>;
    let key = air_proto_key(name, proof_options);
    // A hit is served only when its interactions are the ones handed in: the
    // key holds the name, not the list, and a name whose list varied (a
    // format value, say) would otherwise serve one list for the other. A
    // mismatch builds this list uncached and leaves the entry as it is.
    let mut cache = cache;
    if cache {
        let entries = air_prototype_cache().lock().unwrap();
        if let Some(proto) = entries
            .get(&key)
            .and_then(|p| p.downcast_ref::<Proto<CS>>())
        {
            if proto.bus_interactions() == interactions.as_slice() {
                return proto.clone();
            }
            cache = false;
        }
    }
    let air = Proto::<CS>::new(
        num_columns,
        AuxiliaryTraceBuildData { interactions },
        proof_options,
        step_size,
        constraint_set,
    )
    .with_name(name);
    // Pre-capture the constraint IR so every clone carries it (the prover's
    // CUDA composition arm forces it per instance otherwise). NOT on the guest:
    // the in-VM verifier reaches `build_air` through `VmAirs::new` and never
    // calls `constraint_program()`.
    #[cfg(not(target_arch = "riscv64"))]
    let _ = air.constraint_program();
    if cache {
        air_prototype_cache()
            .lock()
            .unwrap()
            .insert(key, Box::new(air.clone()));
    }
    air
}

/// Create CPU AIR with all constraints and bus interactions, for a CPU table
/// whose timestamps start at `ts_base` (see [`crate::tables::cpu::timestamp_bases`]).
/// Not preprocessed: callers add the `TIMESTAMP` commitment with `with_preprocessed`.
///
/// Only the bases an honest prover produces (multiples of a full table,
/// `4·max_rows::CPU`, at most 2^11 of them) are cached; any other base is built
/// fresh, so proof-declared heights cannot grow the prototype cache.
pub fn create_cpu_air(proof_options: &ProofOptions, ts_base: u64) -> ConcreteVmAir<CpuConstraints> {
    let full_table = crate::tables::cpu::TIMESTAMP_STRIDE * crate::tables::max_rows::CPU as u64;
    build_air_maybe_cached(
        cpu_cols::NUM_COLUMNS,
        cpu_bus_interactions(ts_base),
        proof_options,
        1,
        CpuConstraints,
        &format!("CPU@{ts_base}"),
        ts_base.is_multiple_of(full_table),
    )
}

/// The CPU AIR under the in-row register format
/// ([`crate::tables::register::RegisterFormat::InRow`]): 42 columns, the
/// in-row interactions, today's constraints.
pub fn create_cpu_air_inrow(
    proof_options: &ProofOptions,
    ts_base: u64,
) -> ConcreteVmAir<CpuConstraints> {
    let full_table = crate::tables::cpu::TIMESTAMP_STRIDE * crate::tables::max_rows::CPU as u64;
    build_air_maybe_cached(
        crate::tables::cpu::inrow_cols::NUM_COLUMNS_INROW,
        crate::tables::cpu::bus_interactions_inrow(ts_base),
        proof_options,
        1,
        CpuConstraints,
        &format!("CPU~inrow@{ts_base}"),
        ts_base.is_multiple_of(full_table),
    )
}

/// The residual register table's AIR (`tables::register_residual`), the in-row register format's table of the
/// register accesses a CPU row does not check and of keep-alives.
pub fn create_register_residual_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::register_residual::ResidualConstraints> {
    build_air(
        crate::tables::register_residual::cols::NUM_COLUMNS,
        crate::tables::register_residual::bus_interactions(),
        proof_options,
        1,
        crate::tables::register_residual::ResidualConstraints,
        "MEMW_R~residual",
    )
}

/// REGISTER under the in-row register format (`tables::register::inrow`).
pub fn create_register_air_inrow(
    proof_options: &ProofOptions,
    final_pc_ts: u64,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air_maybe_cached(
        crate::tables::register::inrow::cols::NUM_COLUMNS,
        crate::tables::register::inrow::bus_interactions(final_pc_ts),
        proof_options,
        1,
        EmptyConstraints,
        &format!("REGISTER~inrow@{final_pc_ts}"),
        false,
    )
}

/// HALT under the in-row register format (`tables::halt::bus_interactions_inrow`).
pub fn create_halt_air_inrow(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        halt_cols::NUM_COLUMNS,
        crate::tables::halt::bus_interactions_inrow(),
        proof_options,
        1,
        EmptyConstraints,
        "HALT~inrow",
    )
}

/// Create Bitwise AIR with bus interactions.
pub fn create_bitwise_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        bitwise_cols::NUM_COLUMNS,
        bitwise_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "BITWISE",
    )
}

/// Create LT AIR with constraints and bus interactions.
pub fn create_lt_air(proof_options: &ProofOptions) -> ConcreteVmAir<LtConstraints> {
    build_air(
        lt_cols::NUM_COLUMNS,
        lt_bus_interactions(),
        proof_options,
        1,
        LtConstraints,
        "LT",
    )
}

/// Create SHIFT AIR with constraints and bus interactions.
pub fn create_shift_air(proof_options: &ProofOptions) -> ConcreteVmAir<ShiftConstraints> {
    build_air(
        shift_cols::NUM_COLUMNS,
        shift_bus_interactions(),
        proof_options,
        1,
        ShiftConstraints,
        "SHIFT",
    )
}

/// Create the EQ AIR.
pub fn create_eq_air(proof_options: &ProofOptions) -> ConcreteVmAir<EqConstraints> {
    build_air(
        eq_cols::NUM_COLUMNS,
        eq_bus_interactions(),
        proof_options,
        1,
        EqConstraints,
        "EQ",
    )
}

/// Create the BYTEWISE AIR. No polynomial constraints.
pub fn create_bytewise_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        bytewise_cols::NUM_COLUMNS,
        bytewise_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "BYTEWISE",
    )
}

/// Create the STORE AIR.
pub fn create_store_air(proof_options: &ProofOptions) -> ConcreteVmAir<StoreConstraints> {
    build_air(
        store_cols::NUM_COLUMNS,
        store_bus_interactions(),
        proof_options,
        1,
        StoreConstraints,
        "STORE",
    )
}

/// Create the CPU32 AIR.
pub fn create_cpu32_air(proof_options: &ProofOptions) -> ConcreteVmAir<Cpu32Constraints> {
    build_air(
        cpu32_cols::NUM_COLUMNS,
        cpu32_bus_interactions(),
        proof_options,
        1,
        Cpu32Constraints,
        "CPU32",
    )
}

/// Create MEMW AIR with constraints and bus interactions.
pub fn create_memw_air(proof_options: &ProofOptions) -> ConcreteVmAir<MemwConstraints> {
    build_air(
        memw_cols::NUM_COLUMNS,
        memw_bus_interactions(),
        proof_options,
        1,
        MemwConstraints,
        "MEMW",
    )
}

/// Create MEMW_A (aligned) AIR with constraints and bus interactions: the
/// timestamp order by an LT lookup, the per-table STARK's form.
pub fn create_memw_aligned_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<MemwAlignedConstraints> {
    create_memw_aligned_air_for(
        proof_options,
        crate::tables::memw_aligned::MemwAlignedOrder::Lt,
    )
}

/// [`create_memw_aligned_air`] with the timestamp order in `order`'s form:
/// the same columns and constraints, its interactions
/// ([`crate::tables::memw_aligned::bus_interactions_for`]).
///
/// Each form is its own prototype in [`air_prototype_cache`], whose key is the
/// name: under one name the interactions must be a pure function of the
/// table, or the first form built in a process would be served for the other.
/// The limbs' prototype is cached as `MEMW_A~limbs` and its clone named
/// `MEMW_A`, as today's.
pub fn create_memw_aligned_air_for(
    proof_options: &ProofOptions,
    order: crate::tables::memw_aligned::MemwAlignedOrder,
) -> ConcreteVmAir<MemwAlignedConstraints> {
    use crate::tables::memw_aligned::MemwAlignedOrder;
    let cached = match order {
        MemwAlignedOrder::Lt => "MEMW_A",
        MemwAlignedOrder::Limbs => "MEMW_A~limbs",
    };
    build_air(
        memw_aligned_cols::NUM_COLUMNS,
        crate::tables::memw_aligned::bus_interactions_for(order),
        proof_options,
        1,
        MemwAlignedConstraints,
        cached,
    )
    .with_name("MEMW_A")
}

/// Create MEMW_R (register) AIR with constraints and bus interactions.
pub fn create_memw_register_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<MemwRegisterConstraints> {
    build_air(
        memw_register_cols::NUM_COLUMNS,
        memw_register_bus_interactions(),
        proof_options,
        1,
        MemwRegisterConstraints,
        "MEMW_R",
    )
}

/// Create LOAD AIR with constraints and bus interactions.
pub fn create_load_air(proof_options: &ProofOptions) -> ConcreteVmAir<LoadConstraints> {
    build_air(
        load_cols::NUM_COLUMNS,
        load_bus_interactions(),
        proof_options,
        1,
        LoadConstraints,
        "LOAD",
    )
}

/// The MEM_LOAD AIR (`tables::mem_load`): a CPU load checked in one row with
/// its memory tokens, under the fused memory format.
pub fn create_mem_load_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::mem_load::MemLoadConstraints> {
    build_air(
        crate::tables::mem_load::cols::NUM_COLUMNS,
        crate::tables::mem_load::bus_interactions(),
        proof_options,
        1,
        crate::tables::mem_load::MemLoadConstraints,
        "MEM_LOAD",
    )
}

/// The MEM_STORE AIR (`tables::mem_store`): a CPU store checked in one row
/// with its memory tokens, under the fused memory format.
pub fn create_mem_store_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::mem_store::MemStoreConstraints> {
    build_air(
        crate::tables::mem_store::cols::NUM_COLUMNS,
        crate::tables::mem_store::bus_interactions(),
        proof_options,
        1,
        crate::tables::mem_store::MemStoreConstraints,
        "MEM_STORE",
    )
}

/// The CPU word tables' AIRs (`tables::word_cpu`), under the word memory
/// format, each named by its table.
macro_rules! word_cpu_air {
    ($(#[$doc:meta])* $fn:ident, $module:ident, $constraints:ident, $name:literal) => {
        $(#[$doc])*
        pub fn $fn(
            proof_options: &ProofOptions,
        ) -> ConcreteVmAir<crate::tables::$module::$constraints> {
            build_air(
                crate::tables::$module::cols::NUM_COLUMNS,
                crate::tables::$module::bus_interactions(),
                proof_options,
                1,
                crate::tables::$module::$constraints,
                $name,
            )
        }
    };
}

word_cpu_air!(
    /// The MEM_LOAD8 AIR (`tables::mem_load8`): an LD of one whole word.
    create_mem_load8_air, mem_load8, MemLoad8Constraints, "MEM_LOAD8"
);
word_cpu_air!(
    /// The MEM_STORE8 AIR (`tables::mem_store8`): an SD of one whole word.
    create_mem_store8_air, mem_store8, MemStore8Constraints, "MEM_STORE8"
);
word_cpu_air!(
    /// The MEM_LOADW AIR (`tables::mem_loadw`): a narrower load inside one word.
    create_mem_loadw_air, mem_loadw, MemLoadWConstraints, "MEM_LOADW"
);
word_cpu_air!(
    /// The MEM_STOREW AIR (`tables::mem_storew`): a narrower store inside one word.
    create_mem_storew_air, mem_storew, MemStoreWConstraints, "MEM_STOREW"
);
word_cpu_air!(
    /// The MEM_LOAD2W AIR (`tables::mem_load2w`): a load across two words.
    create_mem_load2w_air, mem_load2w, MemLoad2WConstraints, "MEM_LOAD2W"
);
word_cpu_air!(
    /// The MEM_STORE2W AIR (`tables::mem_store2w`): a store across two words.
    create_mem_store2w_air, mem_store2w, MemStore2WConstraints, "MEM_STORE2W"
);

/// The MEMW_W AIR (`tables::memw_w`): a chip's access to one RAM word, under
/// the word memory format.
pub fn create_memw_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::memw_w::MemwWordConstraints> {
    build_air(
        crate::tables::memw_w::cols::NUM_COLUMNS,
        crate::tables::memw_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::memw_w::MemwWordConstraints,
        "MEMW_W",
    )
}

/// The PAGE_W AIR of `config`'s page (`tables::page_w`), its preprocessed
/// prefix by the page's kind, or the reason there is none (a base that is not
/// page-aligned).
pub fn create_page_w_air(
    proof_options: &ProofOptions,
    config: &crate::tables::page::PageConfig,
) -> Result<VmAir, String> {
    use crate::tables::page_w;
    let air = build_air(
        page_w::cols::NUM_COLUMNS,
        page_w::bus_interactions(config.page_base, config.is_private_input)?,
        proof_options,
        1,
        EmptyConstraints,
        &format!("{}0x{:x}", page_w::NAME_PREFIX, config.page_base),
    );
    let columns = config.clone();
    Ok(Box::new(air.with_lazy_preprocessed_columns(
        page_w::lazy_commitment(config, proof_options),
        page_w::num_preprocessed_cols(config),
        std::sync::Arc::new(move || page_w::preprocessed_columns_of(&columns)),
    )))
}

/// The AIR of `table`, one of the page tables cut from `configs`
/// (`tables::page_w::page_tables`): a page's [`create_page_w_air`], or a
/// block's, named for its class, base and pages, its `OFFSET` preprocessed at
/// the block's height; or the reason there is none (a table not aligned to its
/// span, past the cap, or whose pages are not its own).
pub fn create_page_table_air(
    proof_options: &ProofOptions,
    table: &crate::tables::page_w::PageTable,
    configs: &[crate::tables::page::PageConfig],
) -> Result<VmAir, String> {
    use crate::tables::page_w::{self, PageTableKind};
    page_w::check_page_table(table)?;
    let pages = table.configs(configs)?;
    if table.kind == PageTableKind::Page {
        return create_page_w_air(proof_options, &pages[0]);
    }
    let air = build_air(
        page_w::page_table_width(table),
        page_w::page_table_interactions(table, configs)?,
        proof_options,
        1,
        EmptyConstraints,
        &table.name(),
    );
    let rows = table.rows();
    Ok(Box::new(air.with_lazy_preprocessed_columns(
        page_w::page_table_lazy_commitment(table, configs, proof_options)?,
        page_w::page_table_num_preprocessed_cols(table, configs)?,
        std::sync::Arc::new(move || vec![page_w::offset_column_of(rows)]),
    )))
}

/// Create DECODE AIR with bus interactions.
///
/// The DECODE table has no transition constraints (it's a pure lookup table).
/// It receives lookups from the CPU table via the DECODE bus.
///
/// For production use with preprocessed verification, chain with `.with_preprocessed()`
/// on the concrete `AirWithBuses` before boxing.
pub fn create_decode_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        decode_cols::NUM_COLUMNS,
        decode_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "DECODE",
    )
}

/// Create MUL AIR with constraints and bus interactions.
pub fn create_mul_air(proof_options: &ProofOptions) -> ConcreteVmAir<MulConstraints> {
    build_air(
        mul_cols::NUM_COLUMNS,
        mul_bus_interactions(),
        proof_options,
        1,
        MulConstraints,
        "MUL",
    )
}

/// Create DVRM AIR with constraints and bus interactions.
pub fn create_dvrm_air(proof_options: &ProofOptions) -> ConcreteVmAir<DvrmConstraints> {
    build_air(
        dvrm_cols::NUM_COLUMNS,
        dvrm_bus_interactions(),
        proof_options,
        1,
        DvrmConstraints,
        "DVRM",
    )
}

/// Create BRANCH AIR with constraints and bus interactions.
///
/// The BRANCH table computes next_pc for branch/jump instructions:
/// - For branches (BEQ, BLT, JAL): next_pc = pc + sign_extend(offset)
/// - For JALR: next_pc = (register + sign_extend(offset)) & ~1
pub fn create_branch_air(proof_options: &ProofOptions) -> ConcreteVmAir<BranchConstraints> {
    build_air(
        branch_cols::NUM_COLUMNS,
        branch_bus_interactions(),
        proof_options,
        1,
        BranchConstraints,
        "BRANCH",
    )
}

/// Create HALT AIR with bus interactions (no transition constraints).
pub fn create_halt_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        halt_cols::NUM_COLUMNS,
        halt_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "HALT",
    )
}

/// Create HINT AIR: a receiver for the `hint` ecall (Ecall receive, the x10/x11/x12
/// register reads, the three ALU `LT` operand range-checks, four output MEMW writes,
/// output byte range-checks) with a single boolean constraint on the multiplicity
/// column `mu`.
pub fn create_hint_air(proof_options: &ProofOptions) -> ConcreteVmAir<HintConstraints> {
    build_air(
        hint_cols::NUM_COLUMNS,
        hint_bus_interactions(),
        proof_options,
        1,
        HintConstraints,
        "HINT",
    )
}

/// Create IS_WH AIR (range check of `DWordWHH` top 48 bits; bus interactions only).
pub fn create_is_wh_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        is_wh_cols::NUM_COLUMNS,
        is_wh_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "IS_WH",
    )
}

/// Create the unified COPY AIR: one streaming copy primitive for memcpy/memmove,
/// memset and the `write` syscall, selected by the decoded functionality columns.
pub fn create_copy_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::copy::CopyConstraints> {
    build_air(
        crate::tables::copy::cols::NUM_COLUMNS,
        crate::tables::copy::bus_interactions(),
        proof_options,
        1,
        crate::tables::copy::CopyConstraints,
        "COPY",
    )
}

pub fn create_arith256_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::arith256::Arith256Constraints> {
    use crate::tables::arith256;
    build_air(
        arith256::cols::NUM_COLUMNS,
        arith256::bus_interactions(),
        proof_options,
        1,
        arith256::Arith256Constraints,
        arith256::NAME,
    )
}

pub fn create_arith256_wide_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::arith256_wide::Arith256WideConstraints> {
    use crate::tables::arith256_wide;
    build_air(
        arith256_wide::cols::NUM_COLUMNS,
        arith256_wide::bus_interactions(),
        proof_options,
        1,
        arith256_wide::Arith256WideConstraints,
        arith256_wide::NAME,
    )
}

pub fn create_arith256_div_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::arith256_div::Arith256DivConstraints> {
    use crate::tables::arith256_div;
    build_air(
        arith256_div::cols::NUM_COLUMNS,
        arith256_div::bus_interactions(),
        proof_options,
        1,
        arith256_div::Arith256DivConstraints,
        arith256_div::NAME,
    )
}

/// The AIR of a BLS12-381 field-call table: FP381 or FP2_381.
pub fn create_fp381_air(
    proof_options: &ProofOptions,
    field: executor::fp381::Field,
) -> ConcreteVmAir<crate::tables::fp381::Fp381Constraints> {
    build_air(
        crate::tables::fp381::Layout::of(field).num_columns(),
        crate::tables::fp381::bus_interactions(field),
        proof_options,
        1,
        crate::tables::fp381::Fp381Constraints { field },
        crate::tables::fp381::name(field),
    )
}

pub fn create_ecrec_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::ecrec_w::EcrecWordConstraints> {
    build_air(
        crate::tables::ecrec_w::cols::NUM_COLUMNS,
        crate::tables::ecrec_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::ecrec_w::EcrecWordConstraints,
        crate::tables::ecrec_w::NAME,
    )
}

pub fn create_keccak_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::keccak_w::KeccakWordConstraints> {
    build_air(
        crate::tables::keccak_w::cols::NUM_COLUMNS,
        crate::tables::keccak_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::keccak_w::KeccakWordConstraints,
        crate::tables::keccak_w::NAME,
    )
}

pub fn create_copy_w_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::copy_w::CopyWordConstraints> {
    build_air(
        crate::tables::copy_w::cols::NUM_COLUMNS,
        crate::tables::copy_w::bus_interactions(),
        proof_options,
        1,
        crate::tables::copy_w::CopyWordConstraints,
        crate::tables::copy_w::NAME,
    )
}

/// Create PAGE AIR with bus interactions for a specific page.
///
/// Each PAGE table instance has its own AIR because the bus interactions
/// include the page_base as a constant. The `page_base` parameter specifies
/// the base address of this page.
///
/// The PAGE table has no transition constraints (it's a pure lookup table).
pub fn create_page_air(
    proof_options: &ProofOptions,
    page_base: u64,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        page_cols::NUM_COLUMNS,
        page_bus_interactions(page_base),
        proof_options,
        1,
        EmptyConstraints,
        &format!("PAGE:0x{:x}", page_base),
    )
}

/// Create REGISTER AIR with bus interactions; the final PC token is consumed at
/// `final_pc_ts` (see [`crate::tables::cpu::final_pc_timestamp`]).
///
/// The REGISTER table provides initial and final tokens for register accesses
/// on the Memory bus (is_register=1).
///
/// Never cached: `final_pc_ts` changes with every proof's CPU row count, and the
/// table is small enough to build per proof.
pub fn create_register_air(
    proof_options: &ProofOptions,
    final_pc_ts: u64,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air_maybe_cached(
        register_cols::NUM_COLUMNS,
        register_bus_interactions(final_pc_ts),
        proof_options,
        1,
        EmptyConstraints,
        &format!("REGISTER@{final_pc_ts}"),
        false,
    )
}

/// Create KECCAK core AIR with ADD constraints and bus interactions.
pub fn create_keccak_air(proof_options: &ProofOptions) -> ConcreteVmAir<KeccakConstraints> {
    build_air(
        keccak_cols::NUM_COLUMNS,
        keccak_bus_interactions(),
        proof_options,
        1,
        KeccakConstraints,
        "KECCAK",
    )
}

/// Create the BLAKE3 6-round compression AIR (syscall variant, one row per call).
pub fn create_blake3_air(proof_options: &ProofOptions) -> ConcreteVmAir<Blake3Constraints> {
    build_air(
        blake3_cols::NUM_COLUMNS,
        blake3_bus_interactions(),
        proof_options,
        1,
        Blake3Constraints,
        "BLAKE3",
    )
}

/// Create KECCAK_RND AIR with pi constraints and bus interactions.
pub fn create_keccak_rnd_air(proof_options: &ProofOptions) -> ConcreteVmAir<KeccakRndConstraints> {
    create_keccak_rnd_air_for(
        proof_options,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
    )
}

/// [`create_keccak_rnd_air`] with `form`'s byte checks: the same columns and
/// constraints.
///
/// Each form is its own prototype in [`air_prototype_cache`], whose key is the
/// name: under one name the interactions must be a pure function of the
/// table, or the first form built in a process would be served for the other
/// (a lean prover's AIR to a full verifier). The lean prototype is cached as
/// `KECCAK_RND~lean` and its clone named `KECCAK_RND`, as today's.
pub fn create_keccak_rnd_air_for(
    proof_options: &ProofOptions,
    form: crate::tables::keccak_rnd::KeccakRndForm,
) -> ConcreteVmAir<KeccakRndConstraints> {
    use crate::tables::keccak_rnd::KeccakRndForm;
    let cached = match form {
        KeccakRndForm::Full => "KECCAK_RND",
        KeccakRndForm::Lean => "KECCAK_RND~lean",
        KeccakRndForm::LeanLocal => "KECCAK_RND~local",
    };
    build_air(
        keccak_rnd_cols::NUM_COLUMNS,
        crate::tables::keccak_rnd::bus_interactions_for(form),
        proof_options,
        1,
        KeccakRndConstraints,
        cached,
    )
    .with_name("KECCAK_RND")
}

/// Create the LOCAL_BYTES AIR (`tables::local_bytes`): no constraint, its
/// three local receivers, and its four leading columns preprocessed — the
/// multilinear verifier checks them against
/// [`crate::tables::local_bytes::preprocessed_columns`]. A block format table
/// alone: no univariate proof commits it, so its univariate root is never
/// read (a deferred zero root stands in).
pub fn create_local_bytes_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    create_local_bytes_air_with(
        proof_options,
        crate::tables::local_bytes::bus_interactions(),
    )
}

/// A test's AIR of `num_columns` committed columns, no constraint, no
/// preprocessed column and `interactions`, named `name`.
pub fn create_plain_air(
    proof_options: &ProofOptions,
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    name: &str,
) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        num_columns,
        interactions,
        proof_options,
        1,
        EmptyConstraints,
        name,
    )
    .with_name(name)
}

/// LOCAL_BYTES' AIR with `interactions` in place of its three receivers: a
/// test's table of another definition (its columns and fixed columns
/// LOCAL_BYTES').
pub fn create_local_bytes_air_with(
    proof_options: &ProofOptions,
    interactions: Vec<BusInteraction>,
) -> ConcreteVmAir<EmptyConstraints> {
    use crate::tables::local_bytes;
    build_air(
        local_bytes::cols::NUM_COLUMNS,
        interactions,
        proof_options,
        1,
        EmptyConstraints,
        "LOCAL_BYTES",
    )
    .with_name("LOCAL_BYTES")
    .with_lazy_preprocessed_columns(
        stark::lookup::LazyCommitment::deferred(|| [0u8; 32]),
        local_bytes::NUM_PRECOMPUTED_COLS,
        std::sync::Arc::new(local_bytes::preprocessed_columns),
    )
}

/// Create KECCAK_RC AIR with bus interactions (preprocessed table).
pub fn create_keccak_rc_air(proof_options: &ProofOptions) -> ConcreteVmAir<EmptyConstraints> {
    build_air(
        keccak_rc_cols::NUM_COLUMNS,
        keccak_rc_bus_interactions(),
        proof_options,
        1,
        EmptyConstraints,
        "KECCAK_RC",
    )
}

/// Create ECSM core AIR (secp256k1 scalar-multiplication orchestrator).
pub fn create_ecsm_air(proof_options: &ProofOptions) -> ConcreteVmAir<EcsmConstraints> {
    build_air(
        ecsm_cols::NUM_COLUMNS,
        ecsm_bus_interactions(),
        proof_options,
        1,
        EcsmConstraints,
        "ECSM",
    )
}

/// Create ECDAS AIR (per-step double/add of the scalar-multiplication sequence).
pub fn create_ecdas_air(proof_options: &ProofOptions) -> ConcreteVmAir<EcdasConstraints> {
    build_air(
        ecdas_cols::NUM_COLUMNS,
        ecdas_bus_interactions(),
        proof_options,
        1,
        EcdasConstraints,
        "ECDAS",
    )
}

/// The ECDAS AIR under [`EcdasForm::Halves`](crate::tables::ecdas::EcdasForm):
/// the relations at 16-bit limb positions. Its own prototype in
/// [`air_prototype_cache`] (`ECDAS~halves`), its clone named `ECDAS`.
pub fn create_ecdas_halves_air(
    proof_options: &ProofOptions,
) -> ConcreteVmAir<crate::tables::ecdas::EcdasHalvesConstraints> {
    use crate::tables::ecdas::{EcdasForm, EcdasHalvesConstraints, bus_interactions_for};
    build_air(
        EcdasForm::Halves.num_columns(),
        bus_interactions_for(EcdasForm::Halves),
        proof_options,
        1,
        EcdasHalvesConstraints,
        "ECDAS~halves",
    )
    .with_name("ECDAS")
}

/// The ECDAS AIR in `form`, named `name`.
pub fn create_ecdas_air_for(
    proof_options: &ProofOptions,
    form: crate::tables::ecdas::EcdasForm,
    name: &str,
) -> VmAir {
    use crate::tables::ecdas::EcdasForm;
    match form {
        EcdasForm::Bytes => Box::new(create_ecdas_air(proof_options).with_name(name)),
        EcdasForm::Halves => Box::new(create_ecdas_halves_air(proof_options).with_name(name)),
    }
}

/// Create ECREC AIR (one ECDSA public-key recovery a row).
pub fn create_ecrec_air(proof_options: &ProofOptions) -> ConcreteVmAir<EcrecConstraints> {
    build_air(
        ecrec_cols::NUM_COLUMNS,
        ecrec_bus_interactions(),
        proof_options,
        1,
        EcrecConstraints,
        "ECREC",
    )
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
            Box::new(crate::continuation::l2g_global_air(
                proof_options,
                EPOCH_TEST_LABEL,
            )),
        ),
        (
            "L2G_MEMORY",
            Box::new(crate::continuation::l2g_memory_air(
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
    crate::continuation::global_memory_air(proof_options, &config, Some([0u8; 32]))
}

/// The number of production table AIRs [`production_airs`] yields: 28 monolithic
/// plus 3 continuation-only.
///
/// Every suite that iterates the list asserts against this. That assert is the
/// point: the list is hand-maintained, so without it a table added to
/// `test_utils` or to `continuation.rs` and forgotten here escapes every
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

#[cfg(test)]
mod air_cache_tests {
    use super::*;
    use stark::lookup::Multiplicity;

    /// The AIR prototype cache keys an entry by name, so a name handed two
    /// interaction lists must still give each list back: a hit is served only
    /// when its list is the one handed in, and a mismatch is built uncached.
    #[test]
    fn two_lists_under_one_name_each_come_back() {
        let opts = ProofOptions::default_test_options();
        let one = vec![BusInteraction::sender(
            7u64,
            Multiplicity::One,
            vec![BusValue::column(0), BusValue::column(1)],
        )];
        let two = vec![BusInteraction::sender(
            7u64,
            Multiplicity::One,
            vec![BusValue::column(1), BusValue::column(0)],
        )];
        let name = "AIR_CACHE_TWO_LISTS";
        for want in [&one, &two, &one, &two] {
            let air = build_air(2, want.clone(), &opts, 1, EmptyConstraints, name);
            assert!(
                air.bus_interactions() == want.as_slice(),
                "the list handed in"
            );
        }
    }
}
