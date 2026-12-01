//! SHA-256 through the compression call (ECALL −1).
//!
//! The call compresses one 64-byte block into a 32-byte state in place:
//! `a0` points at the state (eight big-endian words), `a1` at the block
//! (sixteen big-endian words). The VM serves it only when both pointers are
//! 8-aligned and each operand stays below one `2^32` boundary of its low
//! address word ([`compress_addresses_ok`]); it refuses any other call and
//! stops. So every call here is made on operands that fit: the state is a
//! buffer of this module's own, the block is the caller's bytes in place when
//! they fit and a copy in a buffer of this module's own otherwise. Each
//! buffer holds two disjoint aligned windows and uses one that no `2^32`
//! boundary cuts (a boundary falls inside at most one of two disjoint
//! windows), so no call this module makes is ever refused.
//!
//! [`sha256`] adds the IV, the padding and the length; off the guest
//! (host tests) the compression is computed in software.

/// The call's number, `-1`. Must match the executor's `SHA256_SYSCALL_NUMBER`
/// (`u64::MAX`).
#[cfg(target_arch = "riscv64")]
const SHA256_SYSCALL_NUMBER: usize = usize::MAX;

/// SHA-256's initial state, eight big-endian words.
pub const IV: [u8; 32] = [
    0x6a, 0x09, 0xe6, 0x67, 0xbb, 0x67, 0xae, 0x85, 0x3c, 0x6e, 0xf3, 0x72, 0xa5, 0x4f, 0xf5, 0x3a,
    0x51, 0x0e, 0x52, 0x7f, 0x9b, 0x05, 0x68, 0x8c, 0x1f, 0x83, 0xd9, 0xab, 0x5b, 0xe0, 0xcd, 0x19,
];

/// Whether the VM serves a compression call with the state at `state` and
/// the block at `block`: the executor's own conditions (its SHA-256 arm), so a
/// caller that checks this first never stops the VM. Both 8-aligned; the 32
/// state bytes and the 64 block bytes each below one `2^32` boundary of the
/// low address word. The operands may overlap.
#[inline(always)]
pub fn compress_addresses_ok(state: u64, block: u64) -> bool {
    const TOP: u64 = 1 << 32;
    let below_boundary = |addr: u64, last: u64| (addr & (TOP - 1)) + last < TOP;
    state.is_multiple_of(8)
        && block.is_multiple_of(8)
        && below_boundary(state, 31)
        && below_boundary(block, 63)
}

/// Two aligned windows of `N` bytes, `N + 8` apart, so that at least one of
/// them lies below a single `2^32` boundary of the low address word.
#[repr(C, align(8))]
struct Windows<const N: usize, const M: usize>([u8; M]);

impl<const N: usize, const M: usize> Windows<N, M> {
    const fn new() -> Self {
        assert!(M == 2 * N + 8 && N.is_multiple_of(8));
        Self([0; M])
    }

    /// The offset of a window no `2^32` boundary cuts: the first when it is
    /// whole, else the second.
    fn offset(&self) -> usize {
        const TOP: u64 = 1 << 32;
        let first = self.0.as_ptr() as u64;
        if (first & (TOP - 1)) + (N as u64 - 1) < TOP {
            0
        } else {
            N + 8
        }
    }
}

/// The compression call on a state and a block that fit
/// ([`compress_addresses_ok`]).
#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn compress_call(state: &mut [u8; 32], block: &[u8; 64]) {
    // SAFETY: the call reads the 32 bytes at `a0` and the 64 at `a1` and then
    // writes the 32 at `a0`; both are live borrows of this size.
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") state.as_mut_ptr(), // x10 = the state, replaced
            in("a1") block.as_ptr(),     // x11 = the block
            in("a7") SHA256_SYSCALL_NUMBER,
            options(nostack),
        );
    }
}

/// The compression in software, off the guest.
#[cfg(not(target_arch = "riscv64"))]
fn compress_call(state: &mut [u8; 32], block: &[u8; 64]) {
    compress_soft(state, block);
}

/// SHA-256's compression function on big-endian bytes, in software: the
/// reference the host tests check the call's padding and windows with.
#[cfg_attr(target_arch = "riscv64", allow(dead_code))]
pub fn compress_soft(state: &mut [u8; 32], block: &[u8; 64]) {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let word = |b: &[u8], i: usize| {
        u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
    };
    let mut w = [0u32; 64];
    for (i, wi) in w.iter_mut().enumerate().take(16) {
        *wi = word(block, i);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let init: [u32; 8] = core::array::from_fn(|i| word(state, i));
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = init;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (i, x) in [a, b, c, d, e, f, g, h].into_iter().enumerate() {
        state[4 * i..4 * i + 4].copy_from_slice(&x.wrapping_add(init[i]).to_be_bytes());
    }
}

/// A SHA-256 state the compression call can take in place: 32 bytes in an
/// aligned window no `2^32` boundary cuts.
pub struct State {
    windows: Windows<32, 72>,
    at: usize,
}

impl State {
    /// A state holding `bytes`.
    #[inline]
    pub fn new(bytes: &[u8; 32]) -> Self {
        let mut s = Self {
            windows: Windows::new(),
            at: 0,
        };
        // The offset is read where the buffer lives; a moved `State` reads it
        // again ([`Self::bytes_mut`]).
        s.at = s.windows.offset();
        s.windows.0[s.at..s.at + 32].copy_from_slice(bytes);
        s
    }

    /// The state's bytes.
    #[inline]
    pub fn bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out.copy_from_slice(&self.windows.0[self.at..self.at + 32]);
        out
    }

    /// The state's window, moved to a whole one if the buffer moved since
    /// the last call.
    #[inline]
    fn window(&mut self) -> &mut [u8; 32] {
        let at = self.windows.offset();
        if at != self.at {
            self.windows.0.copy_within(self.at..self.at + 32, at);
            self.at = at;
        }
        (&mut self.windows.0[at..at + 32])
            .try_into()
            .expect("a 32-byte window")
    }

    /// One compression of the state by `block`, through the call: on the
    /// caller's bytes in place when they fit, else on a copy in an aligned
    /// window.
    #[inline]
    pub fn compress(&mut self, block: &[u8; 64]) {
        let state = self.window();
        if compress_addresses_ok(state.as_ptr() as u64, block.as_ptr() as u64) {
            compress_call(state, block);
            return;
        }
        let mut copy = Windows::<64, 136>::new();
        let at = copy.offset();
        copy.0[at..at + 64].copy_from_slice(block);
        let window: &[u8; 64] = (&copy.0[at..at + 64]).try_into().expect("a 64-byte window");
        debug_assert!(compress_addresses_ok(
            state.as_ptr() as u64,
            window.as_ptr() as u64
        ));
        compress_call(state, window);
    }
}

/// One compression of `state` by `block` (big-endian bytes), through the
/// call. Either operand may sit anywhere: [`State::compress`] places them.
#[inline]
pub fn compress(state: &mut [u8; 32], block: &[u8; 64]) {
    let mut s = State::new(state);
    s.compress(block);
    *state = s.bytes();
}

/// SHA-256 of `input`: the IV, the blocks through the call, the padding and
/// the length in one or two final blocks.
pub fn sha256(input: &[u8]) -> [u8; 32] {
    let bit_len = (input.len() as u64)
        .checked_mul(8)
        .expect("a SHA-256 input is below 2^61 bytes");
    let mut state = State::new(&IV);
    let mut chunks = input.chunks_exact(64);
    for chunk in &mut chunks {
        state.compress(chunk.try_into().expect("a 64-byte chunk"));
    }
    let rest = chunks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    last[rest.len()] = 0x80;
    if rest.len() >= 56 {
        state.compress(&last);
        last = [0; 64];
    }
    last[56..].copy_from_slice(&bit_len.to_be_bytes());
    state.compress(&last);
    state.bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The FIPS 180-2 examples: the empty message, "abc", the 448- and
    /// 896-bit messages, a million `a`s.
    #[test]
    fn sha256_matches_the_fips_examples() {
        let cases: [(&[u8], &str); 4] = [
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(hex(&sha256(input)), expected, "{input:?}");
        }
        let million = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(&sha256(&million)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    /// Every length from 0 to 200 at every byte offset hashes as the
    /// one-shot software reference does (a padding boundary at 55/56 and at
    /// each multiple of 64).
    #[test]
    fn sha256_at_every_length_and_offset_matches_software() {
        let data: Vec<u8> = (0..264u32).map(|i| (i * 17 + 3) as u8).collect();
        for len in 0..=200usize {
            for offset in 0..8 {
                let input = &data[offset..offset + len];
                let mut state = IV;
                let mut padded = input.to_vec();
                padded.push(0x80);
                while padded.len() % 64 != 56 {
                    padded.push(0);
                }
                padded.extend_from_slice(&((len as u64) * 8).to_be_bytes());
                for block in padded.chunks_exact(64) {
                    compress_soft(&mut state, block.try_into().unwrap());
                }
                assert_eq!(sha256(input), state, "len {len}, offset {offset}");
            }
        }
    }

    /// The executor's conditions: 8-aligned operands, each below one `2^32`
    /// boundary; overlap allowed.
    #[test]
    fn compress_addresses_ok_is_the_executors_rule() {
        assert!(compress_addresses_ok(0x1000, 0x2000));
        assert!(compress_addresses_ok(0x1000, 0x1000));
        assert!(compress_addresses_ok(0xffff_ffe0, 0xffff_ffc0));
        assert!(!compress_addresses_ok(0x1004, 0x2000));
        assert!(!compress_addresses_ok(0x1000, 0x2001));
        assert!(!compress_addresses_ok(0xffff_ffe8, 0x2000));
        assert!(!compress_addresses_ok(0x1000, 0xffff_ffc8));
        assert!(compress_addresses_ok(0x1_0000_0000, 0x2_ffff_ffc0));
    }

    /// Of a buffer's two windows, the one picked is whole below every
    /// boundary a 72- or 136-byte buffer can straddle.
    #[test]
    fn a_window_is_whole_wherever_the_buffer_sits() {
        const TOP: u64 = 1 << 32;
        for (n, m) in [(32u64, 72u64), (64, 136)] {
            for start in (TOP - m - 8..TOP + 8).step_by(8) {
                let first_whole = (start & (TOP - 1)) + (n - 1) < TOP;
                let at = if first_whole { 0 } else { n + 8 };
                let window = start + at;
                assert!(
                    (window & (TOP - 1)) + (n - 1) < TOP,
                    "{n}-byte window at {window:#x} in a buffer at {start:#x}"
                );
            }
        }
    }
}
