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
    let abi: [(SyscallNumbers, i64); 17] = [
        (Print, 1),
        (Panic, 2),
        (Commit, 64),
        (Halt, 93),
        (Sha256, -1),
        (Keccak256, -5),
        (Ecrec, -12),
        (Arith256, -13),
        (Arith256Wide, -14),
        (Arith256Div, -15),
        (Bn254, -17),
        (Fp381, -19),
        (Fp2Bls381, -20),
        (Fp254, -21),
        (Fp2Bn254, -22),
        (DmaMemcpy, -30),
        (DmaMemset, -31),
    ];
    assert_eq!(abi.len(), SyscallNumbers::ALL.len(), "every syscall pinned");
    for (syscall, a7) in abi {
        assert_eq!(syscall.raw(), a7 as u64, "{syscall:?}");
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
