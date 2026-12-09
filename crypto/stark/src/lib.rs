#[cfg(all(
    any(target_arch = "riscv64", feature = "wasm"),
    feature = "test-faults"
))]
compile_error!("the RISC-V and WASM verifiers cannot be built with test-faults");

#[cfg(feature = "debug-checks")]
pub mod bus_debug;
pub mod closed_ranges;
pub mod commitment;
pub mod constraint_ir;
pub mod constraints;
pub mod context;
pub mod debug;
pub mod device_set;
#[cfg(any(test, feature = "test-utils"))]
pub mod examples;
pub mod frame;
pub mod grinding;
#[cfg(feature = "instruments")]
pub mod instruments;
pub mod lookup;
pub mod multilinear_air;
pub mod multilinear_block;
pub mod multilinear_logup;
pub mod multilinear_table;
// `narrow` is #1013's packed-trace form, imported byte-identical (#1013 is
// its one source of truth). Some of its parts serve #1013's prover only.
#[allow(dead_code)]
pub mod narrow;
pub mod phase_b_split;
pub mod profile_markers;
pub mod proof;
pub mod prove_split;
pub mod regen;
pub mod table;
pub mod trace;
pub mod traits;

#[cfg(test)]
pub mod tests;

/// Configurations of the Prover available in compile time
pub mod config;
