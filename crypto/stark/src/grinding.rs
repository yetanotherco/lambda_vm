//! The grinding primitive and its device dispatch, re-exported so existing
//! call sites read unchanged. Both live in [`crypto::grinding`], which the
//! multilinear prover can also reach.
//!
//! ⚠ The primitive is generic over its hash and carries **no default** — a
//! proof-of-work hash that defaulted would silently keep grinding on keccak for
//! a configuration that had moved everything else. This crate's prover and
//! verifier grind with the digest of their own hash parameter
//! ([`crate::config::GrindingDigest`]), so the proof-of-work hash always
//! follows the transcript hash. [`StarkGrindingDigest`] names keccak-256
//! explicitly for callers that want that hash regardless of the configuration.

pub use crypto::grinding::{
    DeviceGrindKey, GrindDigest, generate_nonce, generate_nonce_maybe_gpu, inner_hash_lanes,
    is_valid_nonce,
};

/// The device grind counters, one per arm, and their reset
/// ([`crypto::grinding`]): what a caller above this crate reads to say which
/// kernel its grinds ran on.
#[cfg(feature = "cuda")]
pub use crypto::grinding::{gpu_grind_calls, gpu_grind_calls_b3, reset_gpu_grind_calls};

/// Keccak-256 as a grinding digest, for callers that want it by name rather than
/// through the configured hash.
pub type StarkGrindingDigest = crypto::hash::platform_keccak::PlatformKeccak256;
