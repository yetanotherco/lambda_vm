//! PoC (zf/blake2b-hash): width adapters between the WHIR node
//! ([`multilinear::whir_commit::Commitment`], 40 bytes under `blake2b-320`)
//! and the recursion's 32-byte BLAKE3 words. At the default width both are
//! the identity. Under `blake2b-320` the recursion does not verify a base
//! proof (its in-circuit hash is BLAKE3); these only keep it compiling.

use multilinear::whir_commit::Commitment;

/// The first 32 bytes of a node.
pub(crate) fn to32(x: impl AsRef<[u8]>) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&x.as_ref()[..32]);
    out
}

/// A 32-byte digest as a node, zero-padded.
pub(crate) fn from32(x: impl AsRef<[u8]>) -> Commitment {
    let mut out = [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
    out[..32].copy_from_slice(&x.as_ref()[..32]);
    out
}

/// [`to32`] through an `Option`.
pub(crate) fn to32o(x: Option<Commitment>) -> Option<[u8; 32]> {
    x.map(to32)
}
