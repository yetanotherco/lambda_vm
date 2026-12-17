use crate::vm::instruction::execution::SyscallNumbers;

/// `raw()` is the inverse of `TryFrom<u64>`: the number the guest puts in `a7`
/// must decode back to the variant it came from. Runs over `ALL`, so a syscall
/// whose `raw()` collides with another's is caught here rather than by a guest
/// silently taking the wrong ecall path.
#[test]
fn raw_round_trips_through_try_from() {
    for &syscall in SyscallNumbers::ALL {
        assert_eq!(
            SyscallNumbers::try_from(syscall.raw()),
            Ok(syscall),
            "a7 = {} must decode back to {syscall:?}",
            syscall.raw()
        );
    }
}

/// The `a7` numbers as the ABI documents them, written here as literals so a
/// pin stands apart from the one list `raw` and `TryFrom` are generated from.
/// (Two syscalls sharing an `a7` is refused at compile time, next to the enum.)
#[test]
fn the_a7_numbers_are_the_documented_abi() {
    use SyscallNumbers::*;
    let abi: [(SyscallNumbers, i64); 20] = [
        (Print, 1),
        (Panic, 2),
        (Commit, 64),
        (Halt, 93),
        (Sha256, -1),
        (Keccak256, -5),
        (Blake2b, -6),
        (Ecrec, -12),
        (Arith256, -13),
        (Arith256Wide, -14),
        (Arith256Div, -15),
        (Bn254, -17),
        (Fp381, -19),
        (Fp2Bls381, -20),
        (Fp254, -21),
        (Fp2Bn254, -22),
        (Jumpdest, -23),
        (Bswap64, -24),
        (DmaMemcpy, -30),
        (DmaMemset, -31),
    ];
    assert_eq!(abi.len(), SyscallNumbers::ALL.len(), "every syscall pinned");
    for (syscall, a7) in abi {
        assert_eq!(syscall.raw(), a7 as u64, "{syscall:?}");
    }
}

/// BSWAP64 (`-24`) reverses `x10`'s bytes in place, writes no other register
/// and moves the pc on by one instruction.
#[test]
fn the_bswap64_call_reverses_x10_alone() {
    use crate::vm::instruction::decoding::Instruction;
    use crate::vm::memory::Memory;
    use crate::vm::registers::Registers;
    for x in [0, u64::MAX, 0x0123_4567_89ab_cdef, 0xff, 0xff << 56] {
        let mut pc = 0x1000;
        let mut registers = Registers::default();
        let mut memory = Memory::default();
        for reg in 1..32 {
            registers.write(reg, 0x1111 * reg as u64).unwrap();
        }
        registers.write(17, (-24i64) as u64).unwrap();
        registers.write(10, x).unwrap();
        let before = registers.to_array();
        Instruction::EcallEbreak
            .run(&mut pc, &mut registers, &mut memory)
            .unwrap();
        let mut want = before;
        want[10] = x.swap_bytes();
        assert_eq!(registers.to_array(), want, "x10 = {x:#x}");
        assert_eq!(pc, 0x1004);
    }
}

/// The retired calls' numbers (the Keccak permutation `-2`, BLAKE3's
/// compression `-3` and absorb `-4`, ECSM `-11`, HINT `-32`) name no syscall:
/// the executor refuses each as an unknown syscall before touching memory.
#[test]
fn the_retired_ecalls_are_unknown_syscalls() {
    use crate::vm::instruction::decoding::Instruction;
    use crate::vm::instruction::execution::ExecutionError;
    use crate::vm::memory::Memory;
    use crate::vm::registers::Registers;
    for a7 in [-2i64, -3, -4, -11, -32] {
        let number = a7 as u64;
        assert!(SyscallNumbers::try_from(number).is_err(), "a7 = {a7}");
        let mut pc = 0;
        let mut registers = Registers::default();
        let mut memory = Memory::default();
        registers.write(17, number).unwrap();
        registers.write(10, 0x1000).unwrap();
        let err = Instruction::EcallEbreak
            .run(&mut pc, &mut registers, &mut memory)
            .unwrap_err();
        assert!(
            matches!(err, ExecutionError::UnknownSyscall(n) if n == number),
            "a7 = {a7}: {err:?}"
        );
    }
}

/// ★ The guest's `keccak256` address rule
/// (`lambda_vm_syscalls::syscalls::keccak256_addresses_ok`, what
/// `keccak256_fits` reads before the call, and what makes the heap copies safe
/// to hash unchecked) implies this executor's: every call the guest makes, the
/// executor takes. Swept over pointers whose buffer ends near a `2^32`
/// boundary (at low and high address words), lengths around the 136-byte
/// windows and digests near the boundary. At a length that is a whole number of
/// blocks the two rules agree exactly.
///
/// Mutation: the guest's `+ 136` dropped (or the executor's rule tightened past
/// the guest's), and a call the guest takes is refused here.
#[test]
fn the_guests_keccak256_rule_implies_the_executors() {
    use crate::vm::instruction::execution::keccak256_addresses_ok as vm;
    use lambda_vm_syscalls::syscalls::keccak256_addresses_ok as guest;
    const TOP: u64 = 1 << 32;
    let (mut taken, mut refused) = (0u32, 0u32);
    for high in [0u64, 1, 0xFFFF_FFFE] {
        for len in [
            0u64,
            1,
            7,
            8,
            31,
            135,
            136,
            137,
            271,
            272,
            273,
            1000,
            1 << 20,
        ] {
            for gap in 0..300u64 {
                // The buffer ends `gap` bytes below the boundary (or crosses it).
                let ptr = high * TOP + (TOP - len.min(TOP) + gap - 150) % TOP;
                for out in [0x1000, TOP - 33, TOP - 32, TOP - 31, TOP - 1] {
                    let out = high * TOP + out;
                    if guest(ptr, len, out) {
                        taken += 1;
                        assert!(vm(ptr, len, out), "{ptr:#x}+{len} → {out:#x}");
                    } else {
                        refused += 1;
                    }
                    if len % 136 == 0 && out == high * TOP + 0x1000 {
                        assert_eq!(guest(ptr, len, out), vm(ptr, len, out), "{ptr:#x}+{len}");
                    }
                }
            }
        }
    }
    assert!(taken > 0 && refused > 0, "{taken} taken, {refused} refused");
}

/// The guest's JUMPDEST binding (`syscalls::jumpdest`) holds the executor's
/// constants (the call's number, the length cap, the run's row budget) and
/// its operand rule is the executor's: swept over bitmap and code pointers
/// near a `2^32` boundary (at low and high address words), misaligned by one,
/// and lengths around the word, the row and the cap, the two agree on every
/// call. So the guest never makes a call the executor refuses, and never
/// walks in software a code the call takes.
///
/// Mutation: either side's cap, budget or rule moved, and a case differs.
#[test]
fn the_guests_jumpdest_rule_is_the_executors() {
    use crate::jumpdest as vm;
    use lambda_vm_syscalls::jumpdest as guest;
    assert_eq!(
        guest::JUMPDEST_SYSCALL_NUMBER as u64,
        vm::JUMPDEST_SYSCALL_NUMBER
    );
    assert_eq!(guest::MAX_CODE_BYTES as u64, vm::MAX_CODE_BYTES);
    assert_eq!(guest::MAX_ROWS as u64, vm::MAX_ROWS);
    const TOP: u64 = 1 << 32;
    let (mut taken, mut refused) = (0u32, 0u32);
    for high in [0u64, 1, 0xFFFF_FFFE] {
        for len in [
            0u64,
            1,
            8,
            9,
            63,
            64,
            65,
            1000,
            vm::MAX_CODE_BYTES,
            vm::MAX_CODE_BYTES + 1,
        ] {
            for gap in [0u64, 8, 16, 72, 1 << 20] {
                for skew in [0u64, 1] {
                    let at = |words: u64| high * TOP + (TOP - 8 * words - gap + skew) % TOP;
                    let (bitmap, code) = (at(vm::bitmap_words(len)), at(vm::source_words(len)));
                    let ok = guest::operands_ok(bitmap, code, len);
                    assert_eq!(
                        ok,
                        vm::operands_ok(bitmap, code, len).is_ok(),
                        "{bitmap:#x} {code:#x} {len}"
                    );
                    if ok { taken += 1 } else { refused += 1 }
                }
            }
        }
    }
    assert!(taken > 0 && refused > 0, "{taken} taken, {refused} refused");
}
