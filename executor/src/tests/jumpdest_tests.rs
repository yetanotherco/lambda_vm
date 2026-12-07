//! The JUMPDEST call (`crate::jumpdest`): the bitmap against the EVM's PC walk
//! and against the byte-by-byte state walk the fixed table states, the call
//! through the instruction (read before write, registers kept), and every
//! refusal named before anything is written.

use crate::jumpdest::{
    JUMPDEST_SYSCALL_NUMBER, JumpdestRefusal, MAX_CODE_BYTES, analyze, bitmap_words, source_words,
    step,
};
use crate::vm::instruction::decoding::Instruction;
use crate::vm::instruction::execution::ExecutionError;
use crate::vm::memory::{GuestMemory, Memory};
use crate::vm::registers::Registers;

/// The bitmap as the JUMPDEST table computes it: one state a byte from 0, a
/// bit where the table says, the state carried across every 64-byte word.
fn lane_walk(code: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; code.len().div_ceil(64)];
    let mut state = 0u8;
    for (i, &byte) in code.iter().enumerate() {
        let (next, hit) = step(state, byte);
        assert!(next <= crate::jumpdest::MAX_PUSH, "state {next}");
        if hit {
            words[i / 64] |= 1 << (i % 64);
        }
        state = next;
    }
    words
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Code dense in PUSHes and JUMPDESTs, as EVM code is.
    fn code(&mut self, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| match self.next() % 8 {
                0 | 1 => 0x5b,
                2 | 3 => 0x60 + (self.next() % 32) as u8,
                _ => self.next() as u8,
            })
            .collect()
    }
}

/// ★ Known answers, then random codes of the lengths around the row's 64
/// bytes and the cap: the PC walk and the state walk give one bitmap.
#[test]
fn the_bitmap_is_the_pc_walks_at_every_length() {
    let cases: &[(&[u8], &[u64])] = &[
        // A JUMPDEST inside PUSH1's data is none; the one after it is.
        (&[0x60, 0x5b, 0x5b], &[0b100]),
        // PUSH32 cut by the end hides everything after it.
        (&[0x5b, 0x7f, 0x5b, 0x5b], &[0b1]),
        // PUSH0 is one opcode; 0x5b in PUSH2's second data byte is data.
        (&[0x5f, 0x5b, 0x61, 0x00, 0x5b, 0x5b], &[0b10_0010]),
        (&[0x5b], &[1]),
        (&[0x00], &[0]),
    ];
    for &(code, want) in cases {
        assert_eq!(analyze(code), want, "{code:02x?}");
        assert_eq!(lane_walk(code), want, "{code:02x?}");
    }
    // 65 destinations: a full word and one bit of the next.
    assert_eq!(analyze(&[0x5b; 65]), vec![u64::MAX, 1]);
    // A PUSH32 whose data crosses the 64-byte word: the state crosses with it.
    let mut crossing = vec![0u8; 62];
    crossing.extend([0x7f]);
    crossing.extend([0x5b; 40]);
    let want = analyze(&crossing);
    assert_eq!(want, vec![0, 0xFF << 31]);
    assert_eq!(lane_walk(&crossing), want);
    let mut rng = Rng(0x5eed_1234);
    for n in [
        1,
        7,
        8,
        63,
        64,
        65,
        127,
        128,
        129,
        1000,
        MAX_CODE_BYTES as usize,
    ] {
        for _ in 0..4 {
            let code = rng.code(n);
            assert_eq!(
                analyze(&code),
                lane_walk(&code),
                "a random code of {n} bytes"
            );
        }
    }
}

const CODE: u64 = 0x2_0000;
const BITMAP: u64 = 0x8_0000;
/// The word every byte a call may write starts as: old bitmap bits.
const SENTINEL: u64 = 0x5A5A_A5A5_0F0F_F0F0;

/// The call with `x10..x12` = `[bitmap, code, n]` on `memory`; the registers
/// and the pc after it are checked unchanged (but the pc's step), and its log
/// carries its rows and its length.
fn call(memory: &mut Memory, [bitmap, code, n]: [u64; 3]) -> Result<(), ExecutionError> {
    let mut pc = 0;
    let mut registers = Registers::default();
    registers.write(17, JUMPDEST_SYSCALL_NUMBER).unwrap();
    for (reg, v) in [(10, bitmap), (11, code), (12, n)] {
        registers.write(reg, v).unwrap();
    }
    let log = Instruction::EcallEbreak.run(&mut pc, &mut registers, memory)?;
    assert_eq!(pc, 4, "the call falls through");
    for (reg, v) in [
        (10, bitmap),
        (11, code),
        (12, n),
        (17, JUMPDEST_SYSCALL_NUMBER),
    ] {
        assert_eq!(registers.read(reg).unwrap(), v, "x{reg} unchanged");
    }
    assert_eq!(
        [log.src1_val, log.src2_val, log.dst_val],
        [JUMPDEST_SYSCALL_NUMBER, bitmap_words(n), n]
    );
    Ok(())
}

fn words(memory: &Memory, at: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|i| memory.load_doubleword(at + 8 * i).unwrap())
        .collect()
}

/// ★ Through the instruction: the bytes of the last word past `n` change
/// nothing, every bitmap word is written whole (old bits gone) and nothing
/// past it; a bitmap over its own code is the code's as it was before.
#[test]
fn the_call_writes_the_bitmap_of_the_code_as_read() {
    let mut rng = Rng(0xabcd_ef01);
    for n in [1u64, 63, 64, 65, 1000] {
        let code = rng.code(n as usize);
        let mut memory = Memory::default();
        memory.write_range(CODE, &code);
        // The rest of the last source word: JUMPDESTs that must not count.
        let end = 8 * source_words(n);
        memory.write_range(CODE + n, &vec![0x5b; (end - n) as usize]);
        let span = bitmap_words(n) + 1;
        for i in 0..span {
            memory.store_doubleword(BITMAP + 8 * i, SENTINEL).unwrap();
        }
        call(&mut memory, [BITMAP, CODE, n]).unwrap();
        let mut want = analyze(&code);
        want.push(SENTINEL);
        assert_eq!(words(&memory, BITMAP, span), want, "{n} bytes");
        // The bitmap over its own code (the same address): the code as read.
        call(&mut memory, [CODE, CODE, n]).unwrap();
        assert_eq!(
            words(&memory, CODE, bitmap_words(n)),
            want[..want.len() - 1],
            "{n} bytes, in place"
        );
    }
}

/// ★ Every refusal by name, before anything is written.
#[test]
fn every_refusal_is_named_and_writes_nothing() {
    const TOP: u64 = 1 << 32;
    let cases: &[([u64; 3], JumpdestRefusal)] = &[
        ([BITMAP, CODE, 0], JumpdestRefusal::Length(0)),
        (
            [BITMAP, CODE, MAX_CODE_BYTES + 1],
            JumpdestRefusal::Length(MAX_CODE_BYTES + 1),
        ),
        (
            [BITMAP + 4, CODE, 8],
            JumpdestRefusal::Misaligned(BITMAP + 4),
        ),
        ([BITMAP, CODE + 1, 8], JumpdestRefusal::Misaligned(CODE + 1)),
        // 65 bytes: two bitmap words, nine code words, each a word over 2^32.
        (
            [TOP - 8, CODE, 65],
            JumpdestRefusal::CrossesBoundary(TOP - 8),
        ),
        (
            [BITMAP, 3 * TOP - 64, 65],
            JumpdestRefusal::CrossesBoundary(3 * TOP - 64),
        ),
    ];
    for &(operands, why) in cases {
        let mut memory = Memory::default();
        memory.write_range(CODE, &[0x5b; 128]);
        let before = memory.snapshot().content_digest();
        match call(&mut memory, operands) {
            Err(ExecutionError::Jumpdest(got)) => assert_eq!(got, why, "{operands:x?}"),
            other => panic!("{operands:x?}: {other:?}"),
        }
        assert_eq!(memory.snapshot().content_digest(), before, "{operands:x?}");
    }
    // The last words below a boundary are taken.
    let mut memory = Memory::default();
    call(&mut memory, [TOP - 16, 2 * TOP - 72, 65]).unwrap();
}
