//! Poseidon1 over Goldilocks at width 16: the constants of the levels'
//! `LFM_HASH` socket (`prover/src/lfm/p1w16_socket.rs`), whose AIR reads
//! them and nothing else from here.
//!
//! The S-box is `x^7`, the smallest exponent coprime to `p − 1`. The Poseidon
//! bounds require at least six full and twenty partial rounds. The paper's
//! margin yields eight and twenty-two. The round constants use the Grain
//! LFSR from Appendix E and match the independent Plonky3 generator.
//!
//! The circulant small MDS row comes from Plonky3. Its square submatrices
//! and invariant-subspace conditions are checked independently. Choosing
//! MDS after the constants changes the security assumptions (eprint 2026/1760).
//!
//! The known answers in `kat.rs` pin the constants through a test-only
//! textbook permutation (`tests.rs`).

pub mod constants;
#[cfg(test)]
mod kat;
#[cfg(test)]
mod tests;

/// Lanes in the permutation's state.
pub const STATE_FELTS: usize = 16;

/// The S-box exponent.
pub const ALPHA: u64 = 7;
/// Full rounds per half; `R_F = 8`.
pub const HALF_FULL_ROUNDS: usize = 4;
/// Partial rounds, S-box on lane 0 only.
pub const PARTIAL_ROUNDS: usize = 22;
/// All rounds.
pub const NUM_ROUNDS: usize = 2 * HALF_FULL_ROUNDS + PARTIAL_ROUNDS;

/// Does round `r` S-box every lane?
pub const fn is_full_round(r: usize) -> bool {
    r < HALF_FULL_ROUNDS || r >= HALF_FULL_ROUNDS + PARTIAL_ROUNDS
}
