//! BLAKE2b compression (EIP-152's `F`) through the BLAKE2B call (ECALL −6).
//!
//! The call takes one 8-aligned block of 27 little-endian words at `a0`: `h`
//! (8, replaced by the result), `m` (16), `t0`, `t1`, and the rounds in the
//! low half of word 26 with `f` (0 or 1) in its high half. The executor
//! refuses a block that is not 8-aligned or that crosses a `2^32` boundary of
//! its low address word; a refused call stops the VM. The wrapper builds the
//! block in its own buffer of two aligned windows, `224` bytes apart, so one
//! of them lies below a single boundary and a valid EVM call is never
//! refused (it can be refused only by a block's round budget).
//!
//! Off the guest, the compression runs in software.

/// The call's number, `-6`. Must match the executor's `BLAKE2B_SYSCALL_NUMBER`
/// (`u64::MAX - 5`).
#[cfg(target_arch = "riscv64")]
const BLAKE2B_SYSCALL_NUMBER: usize = usize::MAX - 5;

/// Words of the call's block, and the words a window takes in the buffer.
#[cfg(target_arch = "riscv64")]
const BLOCK_WORDS: usize = 27;
#[cfg(target_arch = "riscv64")]
const WINDOW_WORDS: usize = BLOCK_WORDS + 1;

/// Two windows of 27 words, 28 words apart: no `2^32` boundary cuts both.
#[cfg(target_arch = "riscv64")]
#[repr(C, align(8))]
struct Windows([u64; 2 * WINDOW_WORDS - 1]);

/// EIP-152's `F`: `h` replaced by the compression of `m` with counter `t`
/// and final-block flag `f` over `rounds` rounds.
#[cfg(target_arch = "riscv64")]
#[inline(never)]
pub fn compress(rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: &[u64; 2], f: bool) {
    let mut buffer = core::mem::MaybeUninit::<Windows>::uninit();
    let first = buffer.as_mut_ptr() as *mut u64;
    const TOP: u64 = 1 << 32;
    // The first window when its 216 bytes stay below one boundary, else the
    // second: the two are 224 bytes apart in a 440-byte buffer, so a
    // boundary that cuts the first leaves the second whole.
    let offset = if (first as u64 & (TOP - 1)) + (8 * BLOCK_WORDS as u64 - 1) < TOP {
        0
    } else {
        WINDOW_WORDS
    };
    // SAFETY: the window is 27 words inside the 55-word buffer, written whole
    // before the call reads it; the call reads the 27 words at `a0` and
    // writes the first 8, which are read back after it.
    unsafe {
        let w = first.add(offset);
        for (i, &word) in h.iter().enumerate() {
            w.add(i).write(word);
        }
        for (i, &word) in m.iter().enumerate() {
            w.add(8 + i).write(word);
        }
        w.add(24).write(t[0]);
        w.add(25).write(t[1]);
        w.add(26).write(u64::from(rounds) | (u64::from(f) << 32));
        core::arch::asm!(
            "ecall",
            in("a0") w,             // x10 = the block; h replaced
            in("a7") BLAKE2B_SYSCALL_NUMBER,
            options(nostack),
        );
        for (i, word) in h.iter_mut().enumerate() {
            *word = w.add(i).read();
        }
    }
}

/// EIP-152's `F` in software, off the guest.
#[cfg(not(target_arch = "riscv64"))]
pub fn compress(rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: &[u64; 2], f: bool) {
    compress_soft(rounds, h, m, t, f);
}

/// The message schedule (RFC 7693, 2.7).
const SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

/// BLAKE2b's initialisation vector (RFC 7693, appendix C.2).
const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// EIP-152's `F` in software: the reference the host tests check against.
#[cfg_attr(target_arch = "riscv64", allow(dead_code))]
pub fn compress_soft(rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: &[u64; 2], f: bool) {
    fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);
    v[12] ^= t[0];
    v[13] ^= t[1];
    if f {
        v[14] = !v[14];
    }
    for i in 0..rounds as usize {
        let s = &SIGMA[i % 10];
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// EIP-152's vector 5 (RFC 7693's "abc", 12 rounds, f = 1).
    #[test]
    fn eip152_vector_5_in_software() {
        let mut h = [
            0x6a09e667f2bdc948,
            0xbb67ae8584caa73b,
            0x3c6ef372fe94f82b,
            0xa54ff53a5f1d36f1,
            0x510e527fade682d1,
            0x9b05688c2b3e6c1f,
            0x1f83d9abfb41bd6b,
            0x5be0cd19137e2179,
        ];
        let mut m = [0u64; 16];
        m[0] = 0x636261;
        compress(12, &mut h, &m, &[3, 0], true);
        assert_eq!(
            h,
            [
                0x0d4d1c983fa580ba,
                0xe9f6129fb697276a,
                0xb7c45a68142f214c,
                0xd1a2ffdb6fbb124b,
                0x2d79ab2a39c5877d,
                0x95cc3345ded552c2,
                0x5a92f1dba88ad318,
                0x239900d4ed8623b9,
            ]
        );
    }
}
