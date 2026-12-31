//! Shared BLAKE3 compression for the Merkle backends, prover chip and CUDA parity tests.
//!
//! [`BLAKE3_ROUNDS`] is the standard seven. The chips, the host commitments and the
//! CUDA kernels all compute standard BLAKE3; [`CANONICAL_OUT_7ROUND`] and
//! [`Blake3Chain`]'s tests check the port against the official `blake3` crate.

pub mod chain;
mod vectors;

pub use chain::{Blake3Chain, Blake3Std, blake3_chain};
pub use vectors::{CANONICAL_OUT_7ROUND, CANONICAL_VECTORS, Vector};

/// The BLAKE3 IV (identical to SHA-256's initial state). `IV[0..4]` seeds
/// `v[8..12]` of the compression working state.
pub const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

/// The BLAKE3 message-schedule permutation, applied between rounds
/// (`m'[i] = m[MSG_PERMUTATION[i]]`).
pub const BLAKE3_MSG_PERMUTATION: [usize; 16] =
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// Rounds of *standard* BLAKE3. At this value [`blake3_compress_rounds`] is
/// bit-for-bit the published compression function — the property the whole
/// external-anchor argument rests on, pinned by
/// `tests::seven_rounds_is_the_blake3_crate`.
pub const BLAKE3_STANDARD_ROUNDS: usize = 7;

/// The round count every BLAKE3 chip in this tree is compiled for — the
/// standalone `LFM_BLAKE3` probe and the `LFM_HASH` socket arm alike. They share
/// one knob deliberately: two would let a sweep leave the two chips describing
/// different hashes.
///
/// Standard BLAKE3, so the `blake3` crate is a direct known-answer test for the
/// primitive *and* for the socket. Both chips' column layouts are `8 · rounds`
/// G-blocks wide.
pub const BLAKE3_ROUNDS: usize = BLAKE3_STANDARD_ROUNDS;

/// The BLAKE3 quarter-round G (spec §2.1).
#[inline]
fn blake3_g(v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(mx);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(12);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(my);
    v[d] = (v[d] ^ v[a]).rotate_right(8);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(7);
}

/// The BLAKE3 compression function `f` (spec §2.2) with the round count as an
/// argument; [`BLAKE3_ROUNDS`] everywhere in production.
///
/// State init: `v[0..8] = h`, `v[8..12] = IV[0..4]`, `v[12] = t as u32`,
/// `v[13] = (t >> 32) as u32`, `v[14] = block_len`, `v[15] = flags`. Each round
/// is 8 G-calls (4 columns then 4 diagonals), permuting the message schedule
/// between rounds. Feed-forward: `out[i] = v[i] ^ v[i+8]`,
/// `out[i+8] = v[i+8] ^ h[i]`. The truncated chaining value is `out[0..8]`.
///
/// The round count is the *only* parameter: everything else — the G function,
/// the message schedule, the counter split, the feed-forward — is fixed. That
/// is what makes `rounds = BLAKE3_STANDARD_ROUNDS` an external anchor for the
/// whole code path rather than for a separate 7-round copy of it, and it is why
/// this is one function with a loop bound instead of two functions.
pub fn blake3_compress_rounds(
    h: &[u32; 8],
    m: &[u32; 16],
    t: u64,
    block_len: u32,
    flags: u32,
    rounds: usize,
) -> [u32; 16] {
    math::opcount::compression();
    let mut v: [u32; 16] = [
        h[0],
        h[1],
        h[2],
        h[3],
        h[4],
        h[5],
        h[6],
        h[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        t as u32,
        (t >> 32) as u32,
        block_len,
        flags,
    ];

    let mut m = *m;
    for r in 0..rounds {
        // Mix the columns.
        blake3_g(&mut v, 0, 4, 8, 12, m[0], m[1]);
        blake3_g(&mut v, 1, 5, 9, 13, m[2], m[3]);
        blake3_g(&mut v, 2, 6, 10, 14, m[4], m[5]);
        blake3_g(&mut v, 3, 7, 11, 15, m[6], m[7]);
        // Mix the diagonals.
        blake3_g(&mut v, 0, 5, 10, 15, m[8], m[9]);
        blake3_g(&mut v, 1, 6, 11, 12, m[10], m[11]);
        blake3_g(&mut v, 2, 7, 8, 13, m[12], m[13]);
        blake3_g(&mut v, 3, 4, 9, 14, m[14], m[15]);
        // Permute between rounds; the permute after the last round is never
        // consumed (oracle: `r < rounds - 1`).
        if r < rounds - 1 {
            let prev = m;
            for (i, &p) in BLAKE3_MSG_PERMUTATION.iter().enumerate() {
                m[i] = prev[p];
            }
        }
    }

    let mut out = [0u32; 16];
    for i in 0..8 {
        out[i] = v[i] ^ v[i + 8];
        out[i + 8] = v[i + 8] ^ h[i];
    }
    out
}

/// The 16-word output of `CANONICAL_VECTORS[i]` — what a chip built from this
/// module must produce.
pub const fn canonical_expected_out(i: usize) -> [u32; 16] {
    CANONICAL_OUT_7ROUND[i]
}
