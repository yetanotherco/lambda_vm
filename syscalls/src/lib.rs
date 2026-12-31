pub mod allocator;
pub mod arith;
pub mod blake2;
pub mod bn254;
pub mod ef_io;
// Guest-only: `_start` + the imported `main` are entry symbols that collide
// with the host C runtime / test harness (Linux errors with "entry symbol
// `main` declared multiple times"; macOS happens to tolerate it, which is why
// host tests passed locally). Same treatment as the global allocator gating.
#[cfg(all(target_arch = "riscv64", not(feature = "external-runtime")))]
pub mod entrypoint;
pub mod fp254;
pub mod fp381;
pub mod jumpdest;
pub mod output;
// Host model of the runtime's `memcmp` in `entrypoint.rs`, swept natively.
#[cfg(test)]
mod memcmp_model;
// Host model of the `fast-memcpy` routine in `entrypoint.rs`, swept natively.
#[cfg(test)]
mod memcpy_model;
pub mod random;
pub mod sha256;
pub mod syscalls;
