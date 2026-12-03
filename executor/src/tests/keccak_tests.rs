//! Tests for the Keccak-f[1600] permutation and the Keccak syscall.

use crate::vm::instruction::decoding::Instruction;
use crate::vm::instruction::execution::{ExecutionError, KECCAK_SYSCALL_NUMBER};
use crate::vm::memory::Memory;
use crate::vm::registers::Registers;

#[test]
fn test_keccak_syscall_rejects_unaligned_state_addr() {
    let mut pc = 0;
    let mut registers = Registers::default();
    let mut memory = Memory::default();

    registers.write(17, KECCAK_SYSCALL_NUMBER).unwrap();
    registers.write(10, 0x1001).unwrap();

    let err = Instruction::EcallEbreak
        .run(&mut pc, &mut registers, &mut memory)
        .unwrap_err();
    assert!(matches!(
        err,
        ExecutionError::UnalignedKeccakStateAddress(0x1001)
    ));
}

#[test]
fn test_keccak_syscall_rejects_overflowing_state_range() {
    let mut pc = 0;
    let mut registers = Registers::default();
    let mut memory = Memory::default();

    registers.write(17, KECCAK_SYSCALL_NUMBER).unwrap();
    registers.write(10, u64::MAX - 191).unwrap();

    let err = Instruction::EcallEbreak
        .run(&mut pc, &mut registers, &mut memory)
        .unwrap_err();
    assert!(matches!(
        err,
        ExecutionError::KeccakStateAddressOverflow(addr) if addr == u64::MAX - 191
    ));
}

// =============================================================================
// Keccak-256 of a guest buffer (KECCAK256_SYSCALL_NUMBER)
// =============================================================================

mod keccak256_call {
    use crate::vm::instruction::decoding::Instruction;
    use crate::vm::instruction::execution::{
        ExecutionError, KECCAK256_SYSCALL_NUMBER, keccak256_digest,
    };
    use crate::vm::memory::Memory;
    use crate::vm::registers::Registers;
    use tiny_keccak::{Hasher, Keccak};

    fn reference(input: &[u8]) -> [u8; 32] {
        let mut hasher = Keccak::v256();
        hasher.update(input);
        let mut out = [0u8; 32];
        hasher.finalize(&mut out);
        out
    }

    /// Deterministic, non-repeating bytes.
    fn bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect()
    }

    /// Runs the ecall over `input` placed at `ptr`, digest at `out`; returns the
    /// digest read back and the log's `(src2_val, dst_val)`.
    fn run_call(input: &[u8], ptr: u64, out: u64) -> Result<([u8; 32], u64, u64), ExecutionError> {
        let mut pc = 0;
        let mut registers = Registers::default();
        let mut memory = Memory::default();
        for (i, b) in input.iter().enumerate() {
            memory.store_byte(ptr + i as u64, *b);
        }
        registers.write(17, KECCAK256_SYSCALL_NUMBER).unwrap();
        registers.write(10, ptr).unwrap();
        registers.write(11, input.len() as u64).unwrap();
        registers.write(12, out).unwrap();
        let log = Instruction::EcallEbreak.run(&mut pc, &mut registers, &mut memory)?;
        assert_eq!(pc, 4, "the call falls through to the next instruction");
        assert_eq!(registers.read(10).unwrap(), ptr, "x10 unchanged");
        assert_eq!(
            registers.read(11).unwrap(),
            input.len() as u64,
            "x11 unchanged"
        );
        assert_eq!(registers.read(12).unwrap(), out, "x12 unchanged");
        let digest: [u8; 32] = memory.load_bytes(out, 32).unwrap().try_into().unwrap();
        Ok((digest, log.src2_val, log.dst_val))
    }

    /// The lengths the padding cases turn on, plus multi-block and multi-KB.
    const LENGTHS: &[usize] = &[
        0, 1, 7, 8, 9, 31, 32, 33, 64, 127, 128, 134, 135, 136, 137, 143, 144, 200, 270, 271, 272,
        273, 407, 408, 409, 1000, 4096, 10_000,
    ];

    #[test]
    fn digest_matches_the_reference_at_every_padding_case() {
        for &len in LENGTHS {
            let input = bytes(len, len as u64 + 1);
            assert_eq!(keccak256_digest(&input), reference(&input), "len {len}");
        }
        // Every length to three blocks and a bit.
        for len in 0..450 {
            let input = bytes(len, 7);
            assert_eq!(keccak256_digest(&input), reference(&input), "len {len}");
        }
    }

    #[test]
    fn the_call_writes_the_reference_digest_at_any_alignment() {
        for &len in LENGTHS {
            for ptr_off in 0..8u64 {
                for out_off in [0u64, 3, 5] {
                    let input = bytes(len, 31 * len as u64 + ptr_off);
                    let ptr = 0x10_000 + ptr_off;
                    let out = 0x40_000 + out_off;
                    let (digest, blocks, logged_ptr) = run_call(&input, ptr, out).unwrap();
                    assert_eq!(
                        digest,
                        reference(&input),
                        "len {len} ptr+{ptr_off} out+{out_off}"
                    );
                    assert_eq!(blocks, len as u64 / 136 + 1, "logged permutation count");
                    assert_eq!(logged_ptr, ptr);
                }
            }
        }
    }

    #[test]
    fn the_digest_may_overwrite_its_own_input() {
        for len in [0usize, 5, 32, 135, 136, 300] {
            let input = bytes(len, 99);
            let ptr = 0x2_0003u64;
            // Output starting inside the input (or right at it).
            let (digest, _, _) = run_call(&input, ptr, ptr + (len as u64) / 2).unwrap();
            assert_eq!(
                digest,
                reference(&input),
                "len {len}: hash of the bytes before the call"
            );
        }
    }

    #[test]
    fn the_call_refuses_operands_across_a_word_boundary() {
        let top = 1u64 << 32;
        for (ptr, len, out) in [
            (top - 135, 0u64, 0x1000u64),
            (top - 100, 99, 0x1000),
            (0x1000, 10, top - 31),
            (0x1000, top, 0x2000),
            (0x1000, u64::MAX, 0x2000),
        ] {
            let mut pc = 0;
            let mut registers = Registers::default();
            let mut memory = Memory::default();
            registers.write(17, KECCAK256_SYSCALL_NUMBER).unwrap();
            registers.write(10, ptr).unwrap();
            registers.write(11, len).unwrap();
            registers.write(12, out).unwrap();
            let err = Instruction::EcallEbreak
                .run(&mut pc, &mut registers, &mut memory)
                .unwrap_err();
            assert!(
                matches!(err, ExecutionError::Keccak256AddressOverflow { .. }),
                "ptr {ptr:#x} len {len} out {out:#x}: {err:?}"
            );
        }
    }
}
