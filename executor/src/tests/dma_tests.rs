use crate::vm::instruction::decoding::Instruction;
use crate::vm::instruction::execution::{
    DMA_MEMCPY_MAX_BYTES, DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_GAP, DMA_MEMSET_SYSCALL_NUMBER,
    ExecutionError, copy_row_width, copy_trace_rows,
};
use crate::vm::memory::Memory;
use crate::vm::registers::Registers;
use proptest::prelude::*;

fn run_dma(memory: &mut Memory, dst: u64, src: u64, count: u64) -> Result<(), ExecutionError> {
    let mut registers = Registers::default();
    let mut pc = 0;
    registers.write(17, DMA_MEMCPY_SYSCALL_NUMBER)?;
    registers.write(10, dst)?;
    registers.write(11, src)?;
    registers.write(12, count)?;
    Instruction::EcallEbreak.run(&mut pc, &mut registers, memory)?;
    Ok(())
}

#[test]
fn dma_memcpy_rejects_wrapping_ranges() {
    let mut memory = Memory::default();
    assert!(run_dma(&mut memory, 0x1000, u64::MAX - 3, 8).is_err());
    assert!(run_dma(&mut memory, u64::MAX - 3, 0x1000, 8).is_err());
}

#[test]
fn dma_memcpy_rejects_oversized_direct_ecall() {
    let mut memory = Memory::default();
    assert!(matches!(
        run_dma(
            &mut memory,
            0x2000,
            0x1000,
            DMA_MEMCPY_MAX_BYTES + 1
        ),
        Err(ExecutionError::DmaChunkTooLarge(n))
            if n == DMA_MEMCPY_MAX_BYTES + 1
    ));
}

/// ★ A memcpy whose first source word sits below address 0 is refused, as
/// the prover's COPY_W walk refuses it (one rule, `dma_first_source_word`):
/// the destination's word offset plus the shift is more than `src`. One whose
/// first source word is address 0, and a zero-length one, run.
#[test]
fn dma_memcpy_refuses_a_source_word_below_address_zero() {
    let mut memory = Memory::default();
    // dst % 8 = 7, shift (3 - 7) % 8 = 4: the first word is 3 - 11.
    for (dst, src) in [(7, 3), (0x1007, 3), (0x1007, 2)] {
        assert!(
            matches!(
                run_dma(&mut memory, dst, src, 8),
                Err(ExecutionError::DmaSourceBelowZero { .. })
            ),
            "dst {dst:#x}, src {src:#x}"
        );
    }
    for (dst, src, n) in [(0x1007, 11, 8), (0x1007, 10, 8), (0, 0, 8), (7, 3, 0)] {
        assert!(
            run_dma(&mut memory, dst, src, n).is_ok(),
            "dst {dst:#x}, src {src:#x}, n {n}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Differentially compare the DMA snapshot semantics against a byte-vector
    /// oracle. The generated ranges cover unaligned copies, both overlap
    /// directions, zero/small/tail lengths, full chunks, and page crossings.
    #[test]
    fn dma_memcpy_matches_snapshot_oracle(
        src_offset in 0usize..768,
        dst_offset in 0usize..768,
        count in 0usize..=DMA_MEMCPY_MAX_BYTES as usize,
        seed in any::<u64>(),
    ) {
        const BASE: u64 = 0x0F00;
        const REGION: usize = 1024;

        let mut initial = vec![0u8; REGION];
        let mut state = seed;
        for byte in &mut initial {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }

        let mut expected = initial.clone();
        let snapshot = expected[src_offset..src_offset + count].to_vec();
        expected[dst_offset..dst_offset + count].copy_from_slice(&snapshot);

        let mut memory = Memory::default();
        for (i, &byte) in initial.iter().enumerate() {
            memory.store_byte(BASE + i as u64, byte);
        }
        run_dma(
            &mut memory,
            BASE + dst_offset as u64,
            BASE + src_offset as u64,
            count as u64,
        )
        .unwrap();

        let actual = memory.load_bytes(BASE, REGION as u64).unwrap();
        prop_assert_eq!(actual, expected);
    }
}

/// Drives the memset ecall directly. `a1` is a *source address* now, not a fill
/// byte: the accelerator performs a propagating copy, and the guest stub is what
/// seeds the first bytes.
fn run_memset(memory: &mut Memory, dst: u64, src: u64, count: u64) -> Result<(), ExecutionError> {
    let mut registers = Registers::default();
    let mut pc = 0;
    registers.write(17, DMA_MEMSET_SYSCALL_NUMBER)?;
    registers.write(10, dst)?;
    registers.write(11, src)?;
    registers.write(12, count)?;
    Instruction::EcallEbreak.run(&mut pc, &mut registers, memory)?;
    Ok(())
}

/// What the guest stub does before the ecall: seed eight bytes with the fill.
fn seed(memory: &mut Memory, dst: u64, fill: u8) {
    for i in 0..8 {
        memory.store_byte(dst + i, fill);
    }
}

#[test]
fn dma_memset_rejects_wrapping_range() {
    let mut memory = Memory::default();
    assert!(run_memset(&mut memory, u64::MAX - 3, 0x2000, 8).is_err());
}

#[test]
fn dma_memset_rejects_oversized_chunk() {
    let mut memory = Memory::default();
    assert!(matches!(
        run_memset(&mut memory, 0x2000, 0x4000, DMA_MEMCPY_MAX_BYTES + 1),
        Err(ExecutionError::DmaChunkTooLarge(n)) if n == DMA_MEMCPY_MAX_BYTES + 1
    ));
}

proptest! {
    /// The stub-plus-ecall pair must reproduce a reference fill for any length and
    /// any destination alignment: the stub seeds `min(8, count)` bytes and the ecall
    /// propagates the rest from them.
    #[test]
    fn dma_memset_matches_reference_fill(
        dst_offset in 0usize..64,
        count in 0usize..=(DMA_MEMCPY_MAX_BYTES as usize + 8),
        fill in 0u8..=255,
    ) {
        const BASE: u64 = 0x9000;
        const REGION: usize = 400;

        let mut expected = vec![0u8; REGION];
        expected[dst_offset..dst_offset + count].fill(fill);

        let mut memory = Memory::default();
        let dst = BASE + dst_offset as u64;
        let seeded = count.min(8);
        for i in 0..seeded as u64 {
            memory.store_byte(dst + i, fill);
        }
        if count > seeded {
            run_memset(&mut memory, dst + seeded as u64, dst, (count - seeded) as u64).unwrap();
        }

        let actual = memory.load_bytes(BASE, REGION as u64).unwrap();
        prop_assert_eq!(actual, expected);
    }
}

/// The operand contract is what pins `value` on an `is_set` row, so the executor
/// must accept exactly the shapes the AIR can prove -- no wider, or an honest
/// execution becomes unprovable, and no narrower, or the AIR admits executions
/// that never happened.
#[test]
fn dma_memset_rejects_every_gap_but_one() {
    for (dst, src, why) in [
        (
            0x2000u64,
            0x2000u64,
            "dst == src leaves the value lanes unconstrained",
        ),
        (0x2004, 0x2000, "a gap under one row width"),
        (0x2020, 0x2000, "a gap over one row width"),
        (0x2000, 0x2008, "dst below src propagates the wrong way"),
    ] {
        let mut memory = Memory::default();
        assert!(
            matches!(
                run_memset(&mut memory, dst, src, 16),
                Err(ExecutionError::DmaMemsetBadGap { .. })
            ),
            "{why} (src {src:#x}, dst {dst:#x})"
        );
    }

    // Rejected for count 0 too. A zero-length call with a *correct* gap is fine and
    // provable (one row, first = end = 1, no read, no write); what this case exercises
    // is `dst == src`, which the guard refuses regardless of count.
    let mut memory = Memory::default();
    assert!(matches!(
        run_memset(&mut memory, 0x2000, 0x2000, 0),
        Err(ExecutionError::DmaMemsetBadGap { .. })
    ));

    // A range crossing the 2^32 limb boundary is accepted, and must be: the AIR's
    // `copy:c:set_gap` is one 64-bit `ADD`, so `dst = src + 8` holds with the carry
    // out of the low limb and every row of the chain is provable. The old limb-wise
    // pair of constraints could not express that carry, and the guard that used to
    // refuse these calls went with them.
    let mut memory = Memory::default();
    let src = 0xFFFF_FFF8u64;
    seed(&mut memory, src, 0x3C);
    run_memset(&mut memory, src + DMA_MEMSET_GAP, src, 8).unwrap();
    assert_eq!(memory.load_byte(0x1_0000_0007), 0x3C);

    // ...including a chain that starts clear of the boundary and walks into it.
    let mut memory = Memory::default();
    let src = 0xFFFF_FF00u64;
    seed(&mut memory, src, 0x5C);
    run_memset(&mut memory, src + DMA_MEMSET_GAP, src, 256).unwrap();
    assert_eq!(memory.load_byte(src + 263), 0x5C);

    // And the one legal shape still works.
    let mut memory = Memory::default();
    seed(&mut memory, 0x2000, 0x5A);
    run_memset(&mut memory, 0x2008, 0x2000, 8).unwrap();
    for addr in 0x2000..0x2010 {
        assert_eq!(memory.load_byte(addr), 0x5A, "byte at {addr:#x}");
    }
}

/// The row helpers are what the trace builder sizes the DMA trace with and what
/// the CLI reports as the accelerator's cost, so pin them to the chunking rule
/// the trace builder actually walks rather than to the closed form itself.
#[test]
fn dma_row_helpers_match_the_chunk_loop() {
    for count in 0..=DMA_MEMCPY_MAX_BYTES {
        // The width no longer depends on either end's alignment, but the pairs are
        // kept so the row count stays pinned if a future schedule reintroduces it.
        for (src, dst) in [(0u64, 0u64), (5, 5), (7, 7), (0, 5), (2, 5), (8, 16)] {
            let mut chunks = 0u64;
            let mut remaining = count;
            let mut offset = 0u64;
            while remaining != 0 {
                let width = u64::from(copy_row_width(src, dst, offset, remaining, false));
                remaining -= width;
                offset += width;
                chunks += 1;
            }
            assert_eq!(
                copy_trace_rows(src, dst, count, false),
                chunks.max(1),
                "src {src}, dst {dst}, count {count}: one row per chunk, and a \
                 zero-length call still takes the degenerate row"
            );
        }
    }
}
