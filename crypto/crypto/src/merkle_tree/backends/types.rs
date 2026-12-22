use crate::hash::blake3::{Blake3Chain, Blake3Std};
use crate::hash::platform_keccak::PlatformKeccak256 as Keccak256;

use super::field_element_vector::{FieldElementPairBackend, FieldElementVectorBackend};

// Vector of field elements backend definitions
pub type BatchKeccak256Backend<F> = FieldElementVectorBackend<F, Keccak256, 32>;

// Fixed-size pair backends (more efficient for FRI layers)
pub type PairKeccak256Backend<F> = FieldElementPairBackend<F, Keccak256, 32>;

/// The BLAKE3 batched-leaf backend, over [`Blake3Chain`] — the single-chunk
/// chain ([`crate::hash::blake3::Blake3Chain`]).
///
/// It is the *same* generic backend the keccak alias is, with the digest
/// swapped, and that is load-bearing rather than an economy. The leaf byte
/// layout, both streaming routes and the parent framing then have one definition
/// each (`field_element_vector.rs`), so the batched and paired families cannot
/// encode a two-element leaf differently: the invariant `stark::config::StarkHash`
/// requires holds because they are one function, not because two implementations
/// were shown to coincide.
///
/// A parent is `Blake3Chain` over the two concatenated 32-byte nodes — 64 bytes,
/// so one compression with `h = IV`, `t = 0`, `block_len = 64`, `flags =
/// CHUNK_START | CHUNK_END | ROOT`. That is bit-for-bit what the device kernel
/// computes (`math-cuda/kernels/blake3.cu`, `blake3_hash_merkle_parent`), which
/// is what will let a GPU tree and a CPU tree be the same tree once the device
/// leaf kernels land.
pub type BatchBlake3Backend<F> = FieldElementVectorBackend<F, Blake3Chain, 32>;

/// The FRI-layer twin of [`BatchBlake3Backend`] — one leaf per fixed pair, no
/// `Vec` per leaf. See there.
pub type PairBlake3Backend<F> = FieldElementPairBackend<F, Blake3Chain, 32>;

/// [`BatchBlake3Backend`] at 7 rounds ([`Blake3Std`]) in every build: the
/// WHIR base proof's BLAKE3 arm. Same leaf bytes, same parent framing.
pub type BatchBlake3StdBackend<F> = FieldElementVectorBackend<F, Blake3Std, 32>;

/// PoC: the WHIR base proof's BLAKE2b-256 arm (32-byte nodes).
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
pub type BatchBlake2b256Backend<F> =
    FieldElementVectorBackend<F, crate::hash::blake2b::Blake2b256, 32>;

/// PoC: the WHIR base proof's BLAKE2b-320 arm (40-byte nodes).
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
pub type BatchBlake2b320Backend<F> =
    FieldElementVectorBackend<F, crate::hash::blake2b::Blake2b320, 40>;
