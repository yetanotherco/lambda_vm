//! Parity: the device BLAKE3 compression function must equal the host reference
//! bit-for-bit.
//!
//! The reference is one function whose only parameter is the round count
//! (`crypto::hash::blake3::blake3_compress_rounds`, re-exported through
//! `blake3_reference` — the same function the host commitment backends and the
//! in-circuit chip use, not a copy of it). At 7 rounds the `blake3` crate is an
//! external known-answer test that certifies the whole device code path — the
//! G function, the message schedule, the counter split, the feed-forward.
//!
//! Every test here needs a GPU, like the rest of this crate's parity suite.

mod blake3_reference;

use blake3_reference::{
    BLAKE3_IV, BLAKE3_STANDARD_ROUNDS, FLAGS_ONE_BLOCK, blake3_compress_rounds,
};
use math_cuda::blake3::{CompressInput, compress_probe, device_rounds};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Inputs that between them move every field of the compression's framing.
///
/// `block_len` and `flags` are state words, not lengths the kernel loops over, so
/// a port that dropped either would still pass on a single value of it — hence
/// the spread, including the 18..=64 range the host's canonical vectors cover and
/// the 36 the LFM socket uses. `t` carries values whose halves differ, since the
/// counter split is a real way to be wrong and a symmetric `t` cannot see it.
fn vectors(seed: u64) -> Vec<CompressInput> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let block_lens = [0u32, 1, 4, 18, 36, 63, 64];
    let flags = [0u32, 1, 2, 8, FLAGS_ONE_BLOCK, 0x0C, 0xFFFF_FFFF];
    let counters = [
        0u64,
        1,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0xB4E1_357D_4A84_EB03,
        u64::MAX,
    ];

    let mut out = Vec::new();
    // Walk the framing exhaustively over random h/m: 7 × 7 × 6 = 294, plus the
    // eight `h = IV` cases below for 302 — not a multiple of the kernel's block
    // width, so the `tid >= n` guard is exercised too.
    for &block_len in block_lens.iter() {
        for &fl in flags.iter() {
            for &t in counters.iter() {
                out.push(CompressInput {
                    h: core::array::from_fn(|_| rng.r#gen::<u32>()),
                    m: core::array::from_fn(|_| rng.r#gen::<u32>()),
                    t,
                    block_len,
                    flags: fl,
                });
            }
        }
    }
    // `h = IV` is the case every real call site uses, and a random h would never
    // hit it: the feed-forward `out[i+8] = v[i+8] ^ h[i]` reads h a second time.
    for _ in 0..8 {
        out.push(CompressInput {
            h: BLAKE3_IV,
            m: core::array::from_fn(|_| rng.r#gen::<u32>()),
            t: 0,
            block_len: 64,
            flags: FLAGS_ONE_BLOCK,
        });
    }
    out
}

fn host_outputs(inputs: &[CompressInput], rounds: usize) -> Vec<[u32; 16]> {
    inputs
        .iter()
        .map(|i| blake3_compress_rounds(&i.h, &i.m, i.t, i.block_len, i.flags, rounds))
        .collect()
}

fn assert_parity(rounds: usize, seed: u64) {
    let inputs = vectors(seed);
    let device = compress_probe(&inputs).unwrap();
    let host = host_outputs(&inputs, rounds);
    assert_eq!(device.len(), host.len());
    for (i, (d, h)) in device.iter().zip(host.iter()).enumerate() {
        assert_eq!(
            d, h,
            "vector {i} mismatch at {rounds} rounds: input {:?}",
            inputs[i]
        );
    }
}

#[test]
fn device_compression_matches_host_at_seven_rounds() {
    assert_parity(BLAKE3_STANDARD_ROUNDS, 7001);
}

/// ★ **The external anchor.** At 7 rounds a message of at most 64 bytes is one
/// chunk and one block, so the whole tree hasher collapses to a single `f`:
/// `h = IV`, the block zero-padded and read as 16 little-endian words, `t = 0`,
/// `block_len` the true length, `flags = CHUNK_START|CHUNK_END|ROOT`. The digest
/// is `out[0..8]` little-endian.
///
/// Runs over every length 0..=64, because the length keys both `block_len` and
/// the padding, and a port that ignored `block_len` would pass at one length.
#[test]
fn seven_rounds_on_device_is_the_blake3_crate() {
    let inputs: Vec<CompressInput> = (0..=64usize)
        .map(|len| {
            let mut block = [0u8; 64];
            for (i, b) in block.iter_mut().take(len).enumerate() {
                *b = (i as u8).wrapping_mul(37).wrapping_add(11);
            }
            CompressInput {
                h: BLAKE3_IV,
                m: core::array::from_fn(|i| {
                    u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap())
                }),
                t: 0,
                block_len: len as u32,
                flags: FLAGS_ONE_BLOCK,
            }
        })
        .collect();

    let device = compress_probe(&inputs).unwrap();
    for (len, out) in device.iter().enumerate() {
        let msg: Vec<u8> = (0..len)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
            .collect();
        let mut ours = [0u8; 32];
        for i in 0..8 {
            ours[4 * i..4 * i + 4].copy_from_slice(&out[i].to_le_bytes());
        }
        assert_eq!(
            ours,
            *blake3::hash(&msg).as_bytes(),
            "device 7-round compression must equal the blake3 crate at length {len}"
        );
    }
}

/// The cubin's compiled-in round count is standard BLAKE3's, so the number
/// the production kernels report matches the host's `BLAKE3_ROUNDS`.
#[test]
fn the_compiled_in_round_count_is_standard() {
    assert_eq!(
        device_rounds().unwrap() as usize,
        BLAKE3_STANDARD_ROUNDS,
        "kernels/blake3.cu was compiled for a non-standard round count"
    );
}
