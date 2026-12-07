//! HALT receives ECALL 93 on one row. MEMW zeroes the general-purpose registers at `2^32 - 1`
//! and reads zero from x10 to enforce a successful exit. The CPU row limit
//! ([`super::cpu::MAX_CPU_ROWS`]) keeps its accesses earlier than that timestamp.
//!
//! At `T+1`, consume the CPU's last next PC token and produce sentinel PC 1. This lets the
//! padding chain reach REGISTER's final token. Omitting the bridge would leave the last real PC
//! or the padding PC unmatched.

use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use super::types::{BusId, GoldilocksExtension, GoldilocksField, VmTable};

// =========================================================================
// Column indices for HALT table
// =========================================================================

/// Timestamp of HALT's register finalization: `2^32 - 1`, the maximum `Word`
/// timestamp (spec `halt.toml`), after every CPU access.
pub const HALT_TIMESTAMP: u64 = (1 << 32) - 1;

/// Column definitions for the HALT table.
pub mod cols {
    /// timestamp[0]: Word (lower 32 bits of halt timestamp)
    pub const TIMESTAMP_0: usize = 0;
    /// timestamp[1]: Word (upper 32 bits of halt timestamp)
    pub const TIMESTAMP_1: usize = 1;

    /// pc[0]: Word (lower 32 bits of the halting instruction's next_pc)
    pub const PC_0: usize = 2;
    /// pc[1]: Word (upper 32 bits of the halting instruction's next_pc)
    pub const PC_1: usize = 3;

    /// Total number of columns
    pub const NUM_COLUMNS: usize = 4;
}

// =========================================================================
// Trace generation
// =========================================================================

/// Generates the HALT trace table from the halt timestamp.
///
/// This produces a single-row table with the timestamp split into DWordWL format.
/// The HALT table expects exactly one ECALL per execution: the executor stops on the
/// first ECALL, so a valid trace always contains exactly one. If a program had multiple
/// ECALLs, the CPU would send multiple bus interactions but HALT only receives one,
/// causing a bus imbalance and proof failure.
pub fn generate_halt_trace(
    timestamp: u64,
    next_pc: u64,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    // CPU timestamps must fit in u32 (timestamp_hi should be 0)
    debug_assert!(
        timestamp <= u32::MAX as u64,
        "HALT timestamp {timestamp} exceeds u32 range"
    );
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(cols::NUM_COLUMNS),
        cols::NUM_COLUMNS,
        1,
    );
    let table = &mut trace.main_table;

    table.set_dword_wl(0, cols::TIMESTAMP_0, timestamp);
    table.set_dword_wl(0, cols::PC_0, next_pc);

    trace
}

// =========================================================================
// Bus interactions
// =========================================================================

/// Returns the 24-element MEMW read bus values for x10 exit code verification.
///
/// Format matches CO24 (read receiver): `[old[0..7], is_register, base_addr[0..1],
/// value[0..7], timestamp[0..1], write2, write4, write8]`.
/// old=0 enforces that x10 was 0 at halt time.
fn halt_read_bus_values(base_addr: u64) -> Vec<BusValue> {
    vec![
        // old[0..7] = 0 (enforces exit code = 0)
        BusValue::constant(0),
        BusValue::constant(0),
        BusValue::constant(0),
        BusValue::constant(0),
        BusValue::constant(0),
        BusValue::constant(0),
        BusValue::constant(0),
        BusValue::constant(0),
        // input (same 16 elements as write format)
        BusValue::constant(1),              // is_register = 1
        BusValue::constant(base_addr),      // base_address[0]
        BusValue::constant(0),              // base_address[1]
        BusValue::constant(0),              // value[0] = 0
        BusValue::constant(0),              // value[1]
        BusValue::constant(0),              // value[2]
        BusValue::constant(0),              // value[3]
        BusValue::constant(0),              // value[4]
        BusValue::constant(0),              // value[5]
        BusValue::constant(0),              // value[6]
        BusValue::constant(0),              // value[7]
        BusValue::constant(HALT_TIMESTAMP), // timestamp[0] = 2^32-1
        BusValue::constant(0),              // timestamp[1]
        BusValue::constant(1),              // write2 = 1
        BusValue::constant(0),              // write4 = 0
        BusValue::constant(0),              // write8 = 0
    ]
}

/// Returns the 16-element MEMW write bus values for a register finalization.
///
/// Format matches CO25 (write receiver): `[is_register, base_addr[0..1], value[0..7],
/// timestamp[0..1], write2, write4, write8]`.
fn halt_write_bus_values(base_addr: u64, value_lo: u64) -> Vec<BusValue> {
    vec![
        BusValue::constant(1),              // is_register = 1
        BusValue::constant(base_addr),      // base_address[0]
        BusValue::constant(0),              // base_address[1]
        BusValue::constant(value_lo),       // value[0]
        BusValue::constant(0),              // value[1]
        BusValue::constant(0),              // value[2]
        BusValue::constant(0),              // value[3]
        BusValue::constant(0),              // value[4]
        BusValue::constant(0),              // value[5]
        BusValue::constant(0),              // value[6]
        BusValue::constant(0),              // value[7]
        BusValue::constant(HALT_TIMESTAMP), // timestamp[0] = 2^32-1
        BusValue::constant(0),              // timestamp[1]
        BusValue::constant(1),              // write2 = 1
        BusValue::constant(0),              // write4 = 0
        BusValue::constant(0),              // write8 = 0
    ]
}

/// HALT's interactions: the ECALL receiver, the 31 register finalizations
/// (MEMW sends the residual register table takes), and the PC bridge on
/// [`BusId::Reg`]: consume the CPU's last next PC at `T+1` and produce the
/// sentinel PC 1, both on x255.
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mut interactions = finalization_interactions();
    let ts_plus_one = || {
        BusValue::linear(vec![
            LinearTerm::Column {
                coefficient: 1,
                column: cols::TIMESTAMP_0,
            },
            LinearTerm::Column {
                coefficient: 1 << 32,
                column: cols::TIMESTAMP_1,
            },
            LinearTerm::Constant(1),
        ])
    };
    let column = |c: usize| BusValue::Packed {
        start_column: c,
        packing: Packing::Direct,
    };
    interactions.push(BusInteraction::sender(
        BusId::Reg,
        Multiplicity::One,
        vec![
            BusValue::constant(255),
            ts_plus_one(),
            column(cols::PC_0),
            column(cols::PC_1),
        ],
    ));
    interactions.push(BusInteraction::receiver(
        BusId::Reg,
        Multiplicity::One,
        vec![
            BusValue::constant(255),
            ts_plus_one(),
            BusValue::constant(1),
            BusValue::constant(0),
        ],
    ));
    interactions
}

/// The ECALL receiver and the 31 register finalizations (MEMW sends).
fn finalization_interactions() -> Vec<BusInteraction> {
    let mut interactions = Vec::with_capacity(36);

    // ECALL receiver: receives [timestamp, cast(rv1, DWordWL)] from CPU
    // rv1 must be 93 (sys_exit) for bus to balance; otherwise proof fails.
    interactions.push(BusInteraction::receiver(
        BusId::Ecall,
        Multiplicity::One,
        vec![
            BusValue::Packed {
                start_column: cols::TIMESTAMP_0,
                packing: Packing::Direct,
            },
            BusValue::Packed {
                start_column: cols::TIMESTAMP_1,
                packing: Packing::Direct,
            },
            BusValue::constant(93), // syscall number lo = sys_exit (93)
            BusValue::constant(0),  // syscall number hi = 0
        ],
    ));

    // x1-x9: write 0 at ts=2^32-1 (zeroize lo registers)
    for i in 1..=9u64 {
        interactions.push(BusInteraction::sender(
            BusId::Memw,
            Multiplicity::One,
            halt_write_bus_values(2 * i, 0),
        ));
    }

    // x10: read with old=0 at ts=2^32-1 (verify exit code = 0)
    // Per spec halt:c:read_zero_exit_code: enforces that x10 was 0 at halt.
    // Non-zero exit code → bus imbalance → proof failure.
    interactions.push(BusInteraction::sender(
        BusId::Memw,
        Multiplicity::One,
        halt_read_bus_values(20),
    ));

    // x11-x31: write 0 at ts=2^32-1 (zeroize hi registers)
    for i in 11..=31u64 {
        interactions.push(BusInteraction::sender(
            BusId::Memw,
            Multiplicity::One,
            halt_write_bus_values(2 * i, 0),
        ));
    }

    interactions
}
