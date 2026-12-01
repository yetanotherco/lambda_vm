//! SHA-256 compression only. Padding and the IV belong to guest code.
//! The syscall ABI uses big-endian bytes for both the state and message.
pub const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
pub const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
pub fn sigma(x: u32, kind: usize) -> u32 {
    match kind {
        0 => x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3),
        1 => x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10),
        2 => x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22),
        3 => x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25),
        _ => unreachable!(),
    }
}
pub fn schedule(m: &[u8; 64]) -> [u32; 64] {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes(m[4 * i..4 * i + 4].try_into().unwrap());
    }
    for i in 16..64 {
        w[i] = w[i - 16]
            .wrapping_add(sigma(w[i - 15], 0))
            .wrapping_add(w[i - 7])
            .wrapping_add(sigma(w[i - 2], 1));
    }
    w
}
pub fn round(s: [u32; 8], w: u32, k: u32) -> [u32; 8] {
    let [a, b, c, d, e, f, g, h] = s;
    let t1 = h
        .wrapping_add(sigma(e, 3))
        .wrapping_add((e & f) ^ (!e & g))
        .wrapping_add(k)
        .wrapping_add(w);
    let t2 = sigma(a, 2).wrapping_add((a & b) ^ (a & c) ^ (b & c));
    [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g]
}
pub fn compress(h: &mut [u8; 32], m: &[u8; 64]) {
    let initial =
        std::array::from_fn(|i| u32::from_be_bytes(h[i * 4..i * 4 + 4].try_into().unwrap()));
    let mut s = initial;
    let w = schedule(m);
    for i in 0..64 {
        s = round(s, w[i], K[i]);
    }
    for i in 0..8 {
        h[4 * i..4 * i + 4].copy_from_slice(&s[i].wrapping_add(initial[i]).to_be_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::{IV, compress};
    use crate::vm::instruction::decoding::Instruction;
    use crate::vm::instruction::execution::{ExecutionError, SHA256_SYSCALL_NUMBER};
    use crate::vm::memory::Memory;
    use crate::vm::registers::Registers;

    fn iv_bytes() -> [u8; 32] {
        let mut h = [0u8; 32];
        for (i, x) in IV.iter().enumerate() {
            h[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
        }
        h
    }

    /// FIPS 180-2's one-block example: "abc".
    #[test]
    fn sha256_abc_vector() {
        let mut h = iv_bytes();
        let mut m = [0; 64];
        m[..4].copy_from_slice(b"abc\x80");
        m[63] = 24;
        compress(&mut h, &m);
        assert_eq!(
            h,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad
            ]
        );
    }

    /// Runs the call with the state at `h` and the block at `m` on a memory
    /// whose bytes are a pattern; returns the memory after it and the result.
    fn run(h: u64, m: u64) -> (Result<(), ExecutionError>, Memory) {
        let mut memory = Memory::default();
        for i in 0..64 {
            memory.store_byte(m.wrapping_add(i), (i * 17 + 1) as u8);
        }
        for i in 0..32 {
            memory.store_byte(h.wrapping_add(i), (i * 23 + 5) as u8);
        }
        let mut registers = Registers::default();
        registers.write(17, SHA256_SYSCALL_NUMBER).unwrap();
        registers.write(10, h).unwrap();
        registers.write(11, m).unwrap();
        let result = Instruction::EcallEbreak
            .run(&mut 0, &mut registers, &mut memory)
            .map(|_| ());
        (result, memory)
    }

    /// An aligned call compresses the state by the block, both read before
    /// the state is written: separate, overlapping and equal operands, and
    /// operands that end right below a `2^32` boundary.
    #[test]
    fn sha256_call_compresses_aligned_and_overlapping_operands() {
        for (h, m) in [
            (0x1000, 0x2000),
            (0x1000, 0x1000),
            (0x1020, 0x1000),
            (0x1000, 0x0fe0),
            (0xffff_ffe0, 0xffff_ff80),
            (0x7_ffff_ffe0, 0x2_0000_0000),
        ] {
            let mut before = Memory::default();
            for i in 0..64 {
                before.store_byte(m + i, (i * 17 + 1) as u8);
            }
            for i in 0..32 {
                before.store_byte(h + i, (i * 23 + 5) as u8);
            }
            let mut expected: [u8; 32] = std::array::from_fn(|i| before.load_byte(h + i as u64));
            let message: [u8; 64] = std::array::from_fn(|i| before.load_byte(m + i as u64));
            compress(&mut expected, &message);
            let (result, memory) = run(h, m);
            result.unwrap_or_else(|e| panic!("{h:#x}, {m:#x}: {e}"));
            let got: [u8; 32] = std::array::from_fn(|i| memory.load_byte(h + i as u64));
            assert_eq!(got, expected, "{h:#x}, {m:#x}");
        }
    }

    /// A pointer that is not 8-aligned, an operand that crosses a `2^32`
    /// boundary of its low address word, and an operand past the end of the
    /// address space are refused, and nothing is written.
    #[test]
    fn sha256_call_refuses_unaligned_crossing_and_overflowing_operands() {
        for (h, m, misaligned) in [
            (0x1004, 0x2000, true),
            (0x1000, 0x2001, true),
            (0xffff_ffe8, 0x2000, false),
            (0x1000, 0xffff_ffc8, false),
            (0xffff_ffff_ffff_ffe8, 0x2000, false),
            (0x1000, 0xffff_ffff_ffff_ffc8, false),
        ] {
            let (result, memory) = run(h, m);
            match result {
                Err(ExecutionError::Sha256Misaligned) if misaligned => {}
                Err(ExecutionError::Sha256AddressOverflow) if !misaligned => {}
                other => panic!("{h:#x}, {m:#x}: {other:?}"),
            }
            for i in 0..32 {
                assert_eq!(
                    memory.load_byte(h.wrapping_add(i)),
                    (i * 23 + 5) as u8,
                    "{h:#x}, {m:#x}: the state was written"
                );
            }
        }
    }
}
