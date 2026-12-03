//! ★ The RPX grind's host/device contract, and the endianness that decides it.
//!
//! The device search takes the 32-byte inner hash as four `u64`s, and the two
//! arms read those bytes in OPPOSITE orders — little-endian lanes for keccak,
//! big-endian felts for RPX. Crossing them compiles, runs, and searches for a
//! nonce under a message the host never hashes; the host check then rejects
//! every nonce the device returns and the prover falls back to the CPU forever,
//! which is a performance cliff with no error attached to it.
//!
//! So the mapping is pinned here against the ORACLE TABLE the CUDA kernel is
//! itself checked against — `RPX_GRIND_VECTORS` in
//! `crypto/math-cuda/tests/host_kat/rpx_kat_vectors.h`, three rows printed by
//! the per-table branch's host implementation. Each row carries the four
//! big-endian `inner_felts`, the smallest valid nonce, and `le_nonce`: what the
//! same kernel answers on the LITTLE-endian reading, which the header records as
//! `u64::MAX` — nothing found. That last column is the endianness control, and
//! it is why these tests need no GPU: they check the HOST side of an agreement
//! whose device side is pinned to the same numbers.

use crate::grinding::{inner_hash_felts, inner_hash_lanes, is_valid_nonce};
use crate::hash::rpx::Rpx256Digest;

/// One row of `RPX_GRIND_VECTORS`: the seed byte (repeated 32 times), the
/// grinding factor, the four BIG-endian inner felts, and the smallest valid
/// nonce.
const RPX_GRIND_VECTORS: [(u8, u8, [u64; 4], u64); 3] = [
    (
        90,
        12,
        [
            17047917526726690733,
            2027278666509702433,
            4678289907902145381,
            4242003890993108442,
        ],
        1342,
    ),
    (
        17,
        13,
        [
            3807340077325453675,
            129745844021573959,
            15014385560057355003,
            944573484564438641,
        ],
        300,
    ),
    (
        32,
        14,
        [
            5597071933014793605,
            8702110216523445336,
            2882478612521280078,
            9429844132731097150,
        ],
        705,
    ),
];

fn seed_of(byte: u8) -> [u8; 32] {
    [byte; 32]
}

/// ★★ `inner_hash_felts` reproduces the oracle's four felts, on every row.
///
/// This is the mapping itself: the four `u64`s the device search is handed.
/// Nothing in this repository produced these numbers — they are the per-table
/// branch's host implementation, and the CUDA kernel is checked against the
/// same table.
#[test]
fn the_inner_felts_match_the_device_oracle_table() {
    for (byte, factor, want, _) in RPX_GRIND_VECTORS {
        let got = inner_hash_felts::<Rpx256Digest>(&seed_of(byte), factor);
        assert_eq!(got, want, "seed 0x{byte:02x}, factor {factor}");
    }
}

/// ★ And the oracle's nonce passes the HOST predicate — the agreement the
/// device dispatch rests on, checked without a device.
#[test]
fn the_oracle_nonce_passes_the_host_predicate() {
    for (byte, factor, _, nonce) in RPX_GRIND_VECTORS {
        assert!(
            is_valid_nonce::<Rpx256Digest>(&seed_of(byte), nonce, factor),
            "seed 0x{byte:02x}, factor {factor}: nonce {nonce} rejected"
        );
    }
}

/// ⚠⚠ **THE ENDIANNESS CONTROL.** The little-endian reading of the same inner
/// hash is a DIFFERENT message.
///
/// Without this, `inner_hash_felts` could be `inner_hash_lanes` with a new name
/// and every test above would still pass — they would simply all be about the
/// wrong four `u64`s together. The header records `le_nonce = u64::MAX` for all
/// three rows: on the little-endian reading the kernel finds nothing at all in
/// its scanned block.
#[test]
fn the_little_endian_reading_is_a_different_message() {
    for (byte, factor, felts, _) in RPX_GRIND_VECTORS {
        let seed = seed_of(byte);
        let lanes = inner_hash_lanes::<Rpx256Digest>(&seed, factor);
        assert_ne!(
            lanes, felts,
            "seed 0x{byte:02x}: the two readings must differ, or there is nothing to get wrong"
        );
    }
}

/// ✓ The two readings are byte-reversals of each other, lane for lane — so the
/// difference above is exactly the endianness and not a hash that moved.
#[test]
fn the_two_readings_are_byte_reversals_of_one_another() {
    for (byte, factor, _, _) in RPX_GRIND_VECTORS {
        let seed = seed_of(byte);
        let lanes = inner_hash_lanes::<Rpx256Digest>(&seed, factor);
        let felts = inner_hash_felts::<Rpx256Digest>(&seed, factor);
        for (i, (l, f)) in lanes.iter().zip(&felts).enumerate() {
            assert_eq!(l.swap_bytes(), *f, "lane {i} of seed 0x{byte:02x}");
        }
    }
}
