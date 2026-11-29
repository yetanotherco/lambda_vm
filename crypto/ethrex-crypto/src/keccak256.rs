//! Keccak-256 on the riscv64 guest: one `keccak256` VM call a hash behind a
//! bounded cache of repeated short inputs (`keccak_cache`), and the sponge over
//! the `keccak_permute` precompile for a buffer the call refuses.

#[cfg(target_arch = "riscv64")]
pub(crate) static KECCAK_CACHE: crate::keccak_cache::GuestCache =
    crate::keccak_cache::GuestCache::new();

/// Keccak-256 sponge with an injected permutation function.
///
/// Keccak-f[1600], rate 1088 bits (136 bytes), capacity 512 bits.
/// Padding: `0x01 ... 0x80` (multi-rate, last bit set). The state is a
/// 25-element u64 array; bytes are absorbed into the state via little-endian
/// XOR (matching the standard Keccak byte-to-lane mapping).
///
/// Gated to `riscv64 | test` so the generic function is available to the host
/// unit tests without being dead code in the non-test host build.
#[cfg(any(target_arch = "riscv64", test))]
pub(crate) fn keccak256_with_permute<F: FnMut(&mut [u64; 25])>(
    input: &[u8],
    mut permute: F,
) -> [u8; 32] {
    const RATE: usize = 136;

    let mut state;
    if cfg!(target_endian = "little") && input.len() < RATE {
        state = [0u64; 25];
        // SAFETY: the local state is initialized, writable, and disjoint from
        // input. Its 200-byte allocation exceeds this <136-byte copy. On LE
        // hosts these bytes are exactly Keccak's little-endian lane encoding.
        unsafe {
            core::ptr::copy_nonoverlapping(
                input.as_ptr(),
                state.as_mut_ptr().cast::<u8>(),
                input.len(),
            );
        }
        state[input.len() / 8] |= 1u64 << (8 * (input.len() % 8));
        state[RATE / 8 - 1] |= 0x80u64 << 56;
        permute(&mut state);
    } else {
        let rest = if let Some((first, rest)) = input.split_at_checked(RATE) {
            // The first block absorbed into the zero state is the block itself: its
            // lanes are written straight into the state, with the capacity lanes
            // zero, instead of zeroing 200 bytes and then XORing the block in.
            state = core::array::from_fn(|i| {
                if i < RATE / 8 {
                    let mut buf = [0u8; 8];
                    buf.copy_from_slice(&first[8 * i..8 * i + 8]);
                    u64::from_le_bytes(buf)
                } else {
                    0
                }
            });
            permute(&mut state);
            rest
        } else {
            state = [0u64; 25];
            input
        };
        let mut blocks = rest.chunks_exact(RATE);
        for block in &mut blocks {
            absorb_block(&mut state, block);
            permute(&mut state);
        }

        // Final block with multi-rate padding, absorbed straight into the lanes: the
        // remainder's whole lanes from the input, its last 0..=7 bytes and the 0x01 pad
        // byte assembled into one lane, then the 0x80 pad bit on byte RATE - 1. The same
        // XORs as padding a zeroed RATE-byte copy of the remainder, without the copy:
        // this runs once per hash, and the guest hashes every trie node.
        let mut lanes = blocks.remainder().chunks_exact(8);
        let mut lane = 0;
        for chunk in &mut lanes {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(chunk);
            state[lane] ^= u64::from_le_bytes(buf);
            lane += 1;
        }
        let tail = lanes.remainder();
        let mut last = 0x01u64 << (8 * tail.len());
        if !tail.is_empty() && input.len() >= 8 {
            // The input's last eight bytes end with the tail: load them as one lane and
            // shift out the bytes before the tail, instead of assembling the tail a byte
            // at a time. (On a little-endian target this path only sees inputs of a
            // full block or more.)
            let mut word = [0u8; 8];
            word.copy_from_slice(&input[input.len() - 8..]);
            last |= u64::from_le_bytes(word) >> (64 - 8 * tail.len());
        } else {
            for (i, byte) in tail.iter().enumerate() {
                last |= u64::from(*byte) << (8 * i);
            }
        }
        state[lane] ^= last;
        state[RATE / 8 - 1] ^= 0x80u64 << 56;
        permute(&mut state);
    }

    // Squeeze the first 32 bytes (four lanes) as little-endian.
    let mut output = [0u8; 32];
    for (i, lane) in state.iter().take(4).enumerate() {
        output[i * 8..i * 8 + 8].copy_from_slice(&lane.to_le_bytes());
    }
    output
}

/// Keccak-256 via LambdaVM (riscv64 guest only): one `keccak256` call that
/// absorbs, pads, permutes and squeezes in the VM, or — when the buffer or the
/// output would cross a 2^32 address-word boundary, which the call refuses — the
/// sponge above over the `keccak_permute` syscall.
#[cfg(target_arch = "riscv64")]
pub(crate) fn keccak256_via_lambdavm(input: &[u8]) -> [u8; 32] {
    use lambda_vm_syscalls::syscalls;
    let mut out = [0u8; 32];
    if syscalls::keccak256_fits(input, &out) {
        syscalls::keccak256(input, &mut out);
        return out;
    }
    keccak256_with_permute(input, |s| syscalls::keccak_permute(s))
}

/// XOR one rate-sized block of bytes into the state lanes (little-endian).
#[cfg(any(target_arch = "riscv64", test))]
fn absorb_block(state: &mut [u64; 25], block: &[u8]) {
    for (lane, chunk) in state.iter_mut().zip(block.chunks_exact(8)) {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(chunk);
        *lane ^= u64::from_le_bytes(buf);
    }
}
