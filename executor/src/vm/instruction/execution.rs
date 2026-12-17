use crate::vm::{
    instruction::decoding::{ArithOp, Comparison, Instruction, LoadStoreWidth},
    logs::Log,
    memory::{GuestMemory, MemoryError},
    registers::Registers,
};

const REGULAR_PC_UPDATE: u64 = 4;

/// Declares `SyscallNumbers` with each variant's raw `a7` number, and derives
/// `ALL`, `raw` and `TryFrom<u64>` from that one list: a syscall added to the
/// enum is enumerated by everything driven off `ALL` (the CLI's
/// accelerator-parity test) and encoded and decoded without a second list to
/// keep in sync. A variant without `=> number` is invoked with its
/// discriminant; the accelerator numbers exceed `isize::MAX`, so they cannot
/// be discriminants and are given after `=>`.
macro_rules! syscall_numbers {
    ($($(#[$meta:meta])* $variant:ident = $discriminant:literal $(=> $raw:expr)?,)+) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum SyscallNumbers {
            $($(#[$meta])* $variant = $discriminant,)+
        }

        impl SyscallNumbers {
            /// Every variant, generated alongside the enum.
            pub const ALL: &'static [SyscallNumbers] = &[$(SyscallNumbers::$variant,)+];

            /// The raw `a7` value this syscall is invoked with.
            pub const fn raw(self) -> u64 {
                match self {
                    $(SyscallNumbers::$variant => syscall_numbers!(@raw $variant $($raw)?),)+
                }
            }
        }

        impl TryFrom<u64> for SyscallNumbers {
            type Error = ();
            fn try_from(value: u64) -> Result<Self, Self::Error> {
                $(if value == SyscallNumbers::$variant.raw() {
                    return Ok(SyscallNumbers::$variant);
                })+
                Err(())
            }
        }
    };
    (@raw $variant:ident) => { SyscallNumbers::$variant as u64 };
    (@raw $variant:ident $raw:expr) => { $raw };
}

// No two syscalls share a raw number, so decoding is unambiguous.
const _: () = {
    let all = SyscallNumbers::ALL;
    let mut i = 0;
    while i < all.len() {
        let mut j = i + 1;
        while j < all.len() {
            assert!(
                all[i].raw() != all[j].raw(),
                "two syscalls share a raw number"
            );
            j += 1;
        }
        i += 1;
    }
};

syscall_numbers! {
    Print = 1,
    Panic = 2,
    Commit = 64,
    Halt = 93,
    /// `memcpy` and `memmove` chunks, proven by the COPY table.
    DmaMemcpy = 96 => DMA_MEMCPY_SYSCALL_NUMBER,
    /// `memset` chunks, proven by the same COPY table, which derives the
    /// inverted timestamp order from this number.
    DmaMemset = 97 => DMA_MEMSET_SYSCALL_NUMBER,
    /// Keccak-256 of a guest buffer, proven by the KECCAK table's sponge mode.
    Keccak256 = 98 => KECCAK256_SYSCALL_NUMBER,
    Ecrec = 99 => ECREC_SYSCALL_NUMBER,
    /// One SHA-256 compression, proven by the SHA256 table and its round,
    /// schedule and constant tables.
    Sha256 = 100 => SHA256_SYSCALL_NUMBER,
    /// One 256-bit modular multiply, add or subtract, proven by the ARITH256
    /// table (`crate::arith`).
    Arith256 = 101 => ARITH256_SYSCALL_NUMBER,
    /// A 256-bit multiply-add split at `2^256`, proven by the ARITH256_WIDE
    /// table.
    Arith256Wide = 102 => ARITH256_WIDE_SYSCALL_NUMBER,
    /// A 512-by-256-bit division, proven by the ARITH256_DIV table.
    Arith256Div = 103 => ARITH256_DIV_SYSCALL_NUMBER,
    /// One bn254 G1 scalar multiplication, proven by the BN254 table and its
    /// step table, ECDAS_BN254 (`crate::bn254`).
    Bn254 = 105 => BN254_SYSCALL_NUMBER,
    /// One multiply, add, subtract or invert in BLS12-381's base field, proven
    /// by the FP381 table (`crate::fp381`).
    Fp381 = 107 => FP381_SYSCALL_NUMBER,
    /// The same in BLS12-381's quadratic extension, proven by the FP2_381
    /// table.
    Fp2Bls381 = 108 => FP2_381_SYSCALL_NUMBER,
    /// The FP254 call in BN254's base field.
    Fp254 = 109 => FP254_SYSCALL_NUMBER,
    /// The FP2_254 call in BN254's quadratic extension.
    Fp2Bn254 = 110 => FP2_254_SYSCALL_NUMBER,
    /// The JUMPDEST bitmap of an EVM code, proven by the JUMPDEST table and
    /// its fixed step table (`crate::jumpdest`).
    Jumpdest = 111 => JUMPDEST_SYSCALL_NUMBER,
    /// `x10` with its eight bytes reversed, written back to `x10`.
    Bswap64 = 112 => BSWAP64_SYSCALL_NUMBER,
    /// One BLAKE2b compression (EIP-152's F) on the 27-word block at `x10`,
    /// proven by the BLAKE2B table and its round table (`crate::blake2`).
    Blake2b = 113 => BLAKE2B_SYSCALL_NUMBER,
}

/// BSWAP64 syscall `-24`: `x10` is replaced by `x10.swap_bytes()`; no memory is
/// read or written. Match GP2's `primitives::bswap` (feature `bswap-call`).
pub const BSWAP64_SYSCALL_NUMBER: u64 = u64::MAX - 23;

pub use crate::arith::{
    ARITH256_DIV_SYSCALL_NUMBER, ARITH256_SYSCALL_NUMBER, ARITH256_WIDE_SYSCALL_NUMBER,
};

/// Syscall number for the SHA-256 compression accelerator (`-1`, `u64::MAX`).
///
/// `x10` points at the state (32 bytes, eight big-endian words), replaced by
/// its compression with the 64-byte block at `x11` (sixteen big-endian
/// words); both are read before the state is written, so the operands may
/// overlap. Both pointers are 8-aligned and each operand stays below one
/// `2^32` boundary of its low address word, or the call is refused: a prover
/// that checks memory by aligned words takes each operand as whole words. This
/// is a rule on the guest (its wrapper copies an operand that is not so to an
/// aligned buffer), never what a proof's soundness rests on. Must match
/// `syscalls/src/sha256.rs`.
pub const SHA256_SYSCALL_NUMBER: u64 = u64::MAX;

pub use crate::blake2::BLAKE2B_SYSCALL_NUMBER;
pub use crate::bn254::BN254_SYSCALL_NUMBER;
pub use crate::fp381::{
    FP2_254_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER, FP254_SYSCALL_NUMBER, FP381_SYSCALL_NUMBER,
};
pub use crate::jumpdest::JUMPDEST_SYSCALL_NUMBER;

/// Syscall number for Keccak-256 of a guest buffer (`u64::MAX - 4`, ECALL `-5`,
/// in the hash group `-1 ..= -10`).
///
/// ABI: `x10` = input address (any alignment), `x11` = input length in bytes,
/// `x12` = address the 32-byte digest is written to (any alignment). Registers
/// are left unchanged. The digest is Keccak-256 with the original Keccak padding
/// (`0x01 ... 0x80`), the hash Ethereum uses.
///
/// The input is read at the ecall's timestamp `T` and the digest written at
/// `T + 1`, so the output may overlap the input: the hash is of the bytes as they
/// were before the call.
///
/// The KECCAK table proves the call one row per permutation: block `j` of the
/// padded input is read at `ptr + 136·j`, absorbed into the state carried from
/// row `j - 1`, and permuted; the last row writes the first four lanes. Its
/// address arithmetic adds offsets to the low 32-bit word of `ptr` and `out`
/// without a carry, so the call is refused unless
/// [`keccak256_addresses_ok`] holds — the chip accepts exactly the calls this
/// accepts.
pub const KECCAK256_SYSCALL_NUMBER: u64 = u64::MAX - 4;

/// Bytes of one Keccak-256 block (the rate, 1088 bits).
pub const KECCAK256_RATE_BYTES: u64 = 136;

/// Permutations (KECCAK rows) one Keccak-256 call of `len` bytes makes: one per
/// whole block and one for the padded last block, `⌊len / 136⌋ + 1`.
pub const fn keccak256_blocks(len: u64) -> u64 {
    len / KECCAK256_RATE_BYTES + 1
}

/// Whether a Keccak-256 call's operands fit the chip's address arithmetic:
///
/// - every block's 136-byte window stays below one `2^32` boundary of the low
///   address word: `(ptr mod 2^32) + 136·blocks ≤ 2^32` (this also bounds `len`
///   below `2^32`, which the chip needs for its byte count);
/// - the 32-byte digest does too: `(out mod 2^32) + 31 < 2^32`.
pub fn keccak256_addresses_ok(ptr: u64, len: u64, out: u64) -> bool {
    let window = keccak256_blocks(len).checked_mul(KECCAK256_RATE_BYTES);
    let input_ok = window.is_some_and(|w| {
        (ptr % LOW_LIMB)
            .checked_add(w)
            .is_some_and(|e| e <= LOW_LIMB)
    });
    input_ok && addr_limb_ok(out, 31)
}

/// The permutations of Keccak-256 over `input`, block by block: each item is the
/// state a block's permutation starts from (the previous output with the padded
/// block XORed into its first 17 lanes) and the state it ends in. The digest is
/// the first four lanes of the last item's output, little-endian.
///
/// One function for the executor and the trace builder, so the rows the prover
/// builds are the permutations the VM ran.
pub fn keccak256_permutations(input: &[u8]) -> Vec<([u64; 25], [u64; 25])> {
    const RATE: usize = KECCAK256_RATE_BYTES as usize;
    let blocks = input.len() / RATE + 1;
    let mut out = Vec::with_capacity(blocks);
    let mut state = [0u64; 25];
    for j in 0..blocks {
        let block = keccak256_padded_block(input, j);
        for (lane, chunk) in state.iter_mut().zip(block.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
        }
        let start = state;
        keccak_f1600(&mut state);
        out.push((start, state));
    }
    out
}

/// Block `j` of `input` after Keccak padding: the input's bytes, then on the last
/// block (`j = ⌊len / 136⌋`) `0x01` right after them and `0x80` on byte 135
/// (`0x81` when the two meet).
pub fn keccak256_padded_block(input: &[u8], j: usize) -> [u8; 136] {
    const RATE: usize = KECCAK256_RATE_BYTES as usize;
    let mut block = [0u8; RATE];
    let start = j * RATE;
    let take = input.len().saturating_sub(start).min(RATE);
    block[..take].copy_from_slice(&input[start..start + take]);
    if j == input.len() / RATE {
        block[take] ^= 0x01;
        block[RATE - 1] ^= 0x80;
    }
    block
}

/// Keccak-256 of `input`, through [`keccak256_permutations`].
pub fn keccak256_digest(input: &[u8]) -> [u8; 32] {
    let perms = keccak256_permutations(input);
    let (_, last) = perms.last().expect("at least one block");
    let mut digest = [0u8; 32];
    for (k, lane) in last.iter().take(4).enumerate() {
        digest[8 * k..8 * k + 8].copy_from_slice(&lane.to_le_bytes());
    }
    digest
}

/// Syscall number for the ECDSA public-key recovery accelerator (secp256k1).
///
/// The spec uses ECALL number `-12`, i.e. `u64::MAX - 11 = 0xFFFF_FFFF_FFFF_FFF4`, which
/// the ECREC table puts on the `Ecall` bus as `[lo32, hi32] = [2^32 - 12, 2^32 - 1]`.
pub const ECREC_SYSCALL_NUMBER: u64 = u64::MAX - 11;

/// Bytes the ECREC call writes at `x10`: the key's x and y (32 bytes each, big-endian)
/// and the status doubleword (0 = key, 1 = bailed).
pub const ECREC_OUT_BYTES: u64 = 72;

#[cfg(test)]
thread_local! {
    /// Tests only: every ECREC call on this thread bails (status 1, the key bytes
    /// zero), as a prover that chooses to bail would answer. A bail proves nothing,
    /// so the guest must recompute the same key itself; the executor's own unit
    /// tests check that it does. Compiled into no other build.
    pub(crate) static ECREC_ALWAYS_BAILS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// COPY syscall `-30` for `memcpy` and `memmove`. The Ecall bus uses
/// `[2^32 - 30, 2^32 - 1]`. Match the number in `syscalls/src/syscalls.rs`.
pub const DMA_MEMCPY_SYSCALL_NUMBER: u64 = u64::MAX - 29;
/// Executor cap for one DMA call. The guest chunks larger copies and this cap
/// sizes the snapshot scratch buffer. A host limit, not a rule of the proof:
/// the COPY_W AIR is the specification and proves larger counts (below 2^32),
/// and a range ending exactly at 2^64, with the natural result; the executor
/// refuses both, so the honest prover never builds such a call.
pub const DMA_MEMCPY_MAX_BYTES: u64 = 256;

/// The first source word a memcpy from `src` to `dst` reads: the COPY_W walk
/// aligns the destination to its word and reads the source shifted by the
/// same amount. `None` when that word is below address 0 (`src` at most 14):
/// a call the prover's walk has no row for, so the executor refuses it too.
pub fn dma_first_source_word(src: u64, dst: u64) -> Option<u64> {
    use crate::vm::history::WORD_BYTES;
    src.checked_sub(dst % WORD_BYTES + src.wrapping_sub(dst) % WORD_BYTES)
}

/// Width of a COPY row: eight bytes when possible, one byte for the tail.
/// The AIR permits single-byte rows at any count. Splitting to reach alignment
/// can cost more wide MEMW rows at the edges than it saves with MEMW_A in the body.
/// The executor, trace builder, sizing pass and CLI share this schedule.
pub fn copy_row_width(src: u64, dst: u64, offset: u64, remaining: u64, is_write: bool) -> u8 {
    if remaining < 8 {
        return 1;
    }
    let _ = (src, dst, offset, is_write);
    8
}

/// Count rows using the trace builder's [`copy_row_width`] schedule so sizing
/// matches the rows emitted. The last transfer is terminal. The AIR still
/// requires a first row for a zero-byte call.
pub fn copy_trace_rows(src: u64, dst: u64, count: u64, is_write: bool) -> u64 {
    let mut rows = 0;
    let mut offset = 0u64;
    let mut remaining = count;
    while remaining != 0 {
        let width = u64::from(copy_row_width(src, dst, offset, remaining, is_write));
        offset += width;
        remaining -= width;
        rows += 1;
    }
    rows.max(1)
}
/// COPY syscall `-31` for `memset`, with write before read. Match
/// `syscalls/src/syscalls.rs`. COPY's Ecall decode uses the bitness of
/// `is_set` and `is_write` to restrict syscall numbers to `64`, `-30` and `-31`.
pub const DMA_MEMSET_SYSCALL_NUMBER: u64 = u64::MAX - 30;

/// A DMA memset row writes at `T` and reads at `T+1`. Two COPY_W constraints (the
/// destination key is the source key plus 8, with the source's carry) pin
/// `dst = src + 8` across the address limbs on every memset row, so the read sees the same call's
/// earlier writes and propagates the seed. With `dst == src`, the memory argument
/// would equate a write to its own read and leave all eight value lanes free.
pub const DMA_MEMSET_GAP: u64 = 8;

/// `2^32`. A call's memory operands must not overflow their lower 32-bit address limb when
/// the largest per-access offset is added.
const LOW_LIMB: u64 = 1 << 32;

/// A syscall that drives a specialized in-circuit accelerator chip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Accelerator {
    /// Keccak-256 of a buffer: `keccak256_blocks(len)` KECCAK_W rows a call.
    Keccak256,
    Ecrec,
    /// A BLS12-381 base-field operation: one FP381 row a call.
    Fp381,
    /// A BLS12-381 Fp2 operation: one FP2_381 row a call.
    Fp2Bls381,
    /// A BN254 base-field operation: one FP254 row a call.
    Fp254,
    /// A BN254 Fp2 operation: one FP2_254 row a call.
    Fp2Bn254,
    Dma,
    /// One SHA-256 compression: one SHA256 row, 64 round rows, 48 schedule
    /// rows.
    Sha256,
    /// A 256-bit modular operation: one ARITH256 row a call.
    Arith256,
    /// A 256-bit multiply-add: one ARITH256_WIDE row a call.
    Arith256Wide,
    /// A 512-by-256-bit division: one ARITH256_DIV row a call.
    Arith256Div,
    /// A bn254 G1 scalar multiplication: one BN254 row a call and its
    /// ECDAS_BN254 step rows.
    Bn254,
    /// A code's JUMPDEST bitmap: one JUMPDEST row a 64 code bytes.
    Jumpdest,
    /// A BLAKE2b compression: one BLAKE2B row a call and a BLAKE2B_ROUND row
    /// a round.
    Blake2b,
}

impl SyscallNumbers {
    /// The accelerator this syscall drives, if any. Exhaustive `match self`:
    /// adding a `SyscallNumbers` variant is a compile error here, so a new
    /// accelerator can't be silently missed by counters that consume this.
    pub fn accelerator(self) -> Option<Accelerator> {
        match self {
            // One row per permutation of the call; counters read the
            // permutation count from the log (`src2_val`).
            SyscallNumbers::Keccak256 => Some(Accelerator::Keccak256),
            SyscallNumbers::Ecrec => Some(Accelerator::Ecrec),
            SyscallNumbers::Sha256 => Some(Accelerator::Sha256),
            SyscallNumbers::Arith256 => Some(Accelerator::Arith256),
            SyscallNumbers::Arith256Wide => Some(Accelerator::Arith256Wide),
            SyscallNumbers::Arith256Div => Some(Accelerator::Arith256Div),
            SyscallNumbers::Bn254 => Some(Accelerator::Bn254),
            SyscallNumbers::Jumpdest => Some(Accelerator::Jumpdest),
            SyscallNumbers::Blake2b => Some(Accelerator::Blake2b),
            SyscallNumbers::Fp381 => Some(Accelerator::Fp381),
            SyscallNumbers::Fp254 => Some(Accelerator::Fp254),
            SyscallNumbers::Fp2Bls381 => Some(Accelerator::Fp2Bls381),
            SyscallNumbers::Fp2Bn254 => Some(Accelerator::Fp2Bn254),
            SyscallNumbers::DmaMemcpy | SyscallNumbers::DmaMemset => Some(Accelerator::Dma),
            SyscallNumbers::Print
            | SyscallNumbers::Panic
            | SyscallNumbers::Commit
            | SyscallNumbers::Halt
            | SyscallNumbers::Bswap64 => None,
        }
    }
}

/// Checks that a 32-byte operand does not overflow its lower 32-bit address limb:
/// `(addr mod 2^32) + max_offset < 2^32`. Tables that send an address to the memory
/// bus as a `[lo32, hi32]` pair with the per-access offset added to `lo32` alone
/// cannot represent a carry into `hi32`, so an operand straddling the limb boundary
/// makes the trace unprovable. Used by the ECREC, SHA256 and Keccak-256 ecalls.
fn addr_limb_ok(addr: u64, max_offset: u64) -> bool {
    (addr % LOW_LIMB) + max_offset < LOW_LIMB
}

/// The address a load or store of `offset` from a register holding `base`
/// reaches.
#[inline(always)]
pub(crate) fn effective_address(base: u64, offset: i32) -> u64 {
    (base as i64).wrapping_add(offset as i64) as u64
}

/// The target of a branch or jump `offset` bytes from `pc`.
#[inline(always)]
pub(crate) fn pc_relative(pc: u64, offset: i32) -> u64 {
    (pc as i64).wrapping_add(offset as i64) as u64
}

/// The target of a JALR from a register holding `base`: the sum with its low
/// bit cleared.
#[inline(always)]
pub(crate) fn jalr_target(base: u64, offset: i32) -> u64 {
    (((base as i64).wrapping_add(offset as i64)) & !1) as u64
}

/// A jump's or taken branch's `target`, refused when it is pc 0: that is the
/// halted state, which only the halt call enters (a return with `ra` = 0, a
/// call through a null pointer). Checked before the jump writes anything.
#[inline(always)]
fn jump_target(pc: u64, target: u64) -> Result<u64, ExecutionError> {
    if target == 0 {
        return Err(ExecutionError::ExitWithoutHalt { pc });
    }
    Ok(target)
}

/// The value LUI writes: RV64 sign-extends the 32-bit result to 64 bits.
#[inline(always)]
pub(crate) fn lui_value(imm: u32) -> u64 {
    (imm as i32) as i64 as u64
}

/// The value AUIPC writes: `pc` plus the sign-extended immediate.
#[inline(always)]
pub(crate) fn auipc_value(pc: u64, imm: u32) -> u64 {
    pc.wrapping_add((imm as i32) as i64 as u64)
}

/// The value a load of `width` at `addr` writes to its register, with RV64's
/// sign or zero extension.
#[inline(always)]
pub(crate) fn load_value<M: GuestMemory>(
    memory: &M,
    width: LoadStoreWidth,
    addr: u64,
) -> Result<u64, MemoryError> {
    Ok(match width {
        // RV64: LB sign-extends to 64 bits
        LoadStoreWidth::Byte => (memory.load_byte(addr) as i8) as i64 as u64,
        // RV64: LH sign-extends to 64 bits
        LoadStoreWidth::Half => (memory.load_half(addr)? as i16) as i64 as u64,
        // RV64: LW sign-extends to 64 bits
        LoadStoreWidth::Word => (memory.load_word(addr)? as i32) as i64 as u64,
        // RV64: LD loads 64 bits
        LoadStoreWidth::DoubleWord => memory.load_doubleword(addr)?,
        // RV64: LBU zero-extends to 64 bits
        LoadStoreWidth::ByteUnsigned => memory.load_byte(addr) as u64,
        // RV64: LHU zero-extends to 64 bits
        LoadStoreWidth::HalfUnsigned => memory.load_half(addr)? as u64,
        // RV64: LWU zero-extends to 64 bits
        LoadStoreWidth::WordUnsigned => memory.load_word(addr)? as u64,
    })
}

/// A store of `width` of the register value `value` at `addr`.
#[inline(always)]
pub(crate) fn store_value<M: GuestMemory>(
    memory: &mut M,
    width: LoadStoreWidth,
    addr: u64,
    value: u64,
) -> Result<(), ExecutionError> {
    match width {
        LoadStoreWidth::Byte => memory.store_byte(addr, (value & 0xFF) as u8),
        LoadStoreWidth::Half => memory.store_half(addr, (value & 0xFFFF) as u16)?,
        LoadStoreWidth::Word => memory.store_word(addr, value as u32)?,
        LoadStoreWidth::DoubleWord => memory.store_doubleword(addr, value)?,
        LoadStoreWidth::ByteUnsigned => {
            return Err(ExecutionError::StoreBytesUnsignedNotSupported);
        }
        LoadStoreWidth::HalfUnsigned => {
            return Err(ExecutionError::StoreHalfUnsignedNotSupported);
        }
        LoadStoreWidth::WordUnsigned => {
            return Err(ExecutionError::StoreWordUnsignedNotSupported);
        }
    }
    Ok(())
}

impl Instruction {
    /// Runs the given instruction and returns its execution log
    pub fn run<M: GuestMemory>(
        self,
        pc: &mut u64,
        registers: &mut Registers,
        memory: &mut M,
    ) -> Result<Log, ExecutionError> {
        let log = self.execute(*pc, registers, memory)?;
        *pc = log.next_pc;
        Ok(log)
    }

    /// Executes the given instruction returning the new value of pc, the register to be updated and the new value of said register
    pub(crate) fn execute<M: GuestMemory>(
        self,
        pc: u64,
        registers: &mut Registers,
        memory: &mut M,
    ) -> Result<Log, ExecutionError> {
        Ok(match self {
            Instruction::ArithImm { dst, src, imm, op } => {
                let op1 = registers.read(src)? as i64;
                if matches!(op, ArithOp::Sub) {
                    return Err(ExecutionError::SubImmNotSupported);
                }
                let res = op.apply(op1, imm as i64) as u64;
                registers.write(dst, res)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: op1 as u64,
                    src2_val: 0,
                    dst_val: res,
                }
            }
            Instruction::ArithImmW { dst, src, imm, op } => {
                // W-suffix: operate on lower 32 bits, sign-extend result to 64 bits.
                // Log must store the RAW register value in src1_val (full 64 bits)
                // for the prover's MEMW register chain. The truncation to i32 is only
                // for the ALU computation.
                let raw_src = registers.read(src)?;
                let op1 = raw_src as i32;
                if matches!(op, ArithOp::Sub) {
                    return Err(ExecutionError::SubImmNotSupported);
                }
                let res32 = op.apply_word(op1, imm)?;
                let res = res32 as i64 as u64; // Sign-extend to 64 bits
                registers.write(dst, res)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: raw_src,
                    src2_val: 0,
                    dst_val: res,
                }
            }
            Instruction::JumpAndLinkRegister { dst, base, offset } => {
                let base_value = registers.read(base)?;
                let new_pc = jump_target(pc, jalr_target(base_value, offset))?;
                registers.write(dst, pc.wrapping_add(REGULAR_PC_UPDATE))?;
                Log {
                    current_pc: pc,
                    next_pc: new_pc,
                    src1_val: base_value,
                    src2_val: 0,
                    dst_val: pc.wrapping_add(REGULAR_PC_UPDATE),
                }
            }
            Instruction::JumpAndLink { dst, offset } => {
                let new_pc = jump_target(pc, pc_relative(pc, offset))?;
                registers.write(dst, pc.wrapping_add(REGULAR_PC_UPDATE))?;
                Log {
                    current_pc: pc,
                    next_pc: new_pc,
                    src1_val: 0,
                    src2_val: 0,
                    dst_val: pc.wrapping_add(REGULAR_PC_UPDATE),
                }
            }
            Instruction::Store {
                src,
                offset,
                base,
                width,
            } => {
                let read_value = registers.read(src)?;
                let base = registers.read(base)?;
                let addr = effective_address(base, offset);
                store_value(memory, width, addr, read_value)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: base,
                    src2_val: read_value,
                    dst_val: 0,
                }
            }
            Instruction::Load {
                dst,
                offset,
                base,
                width,
            } => {
                let base = registers.read(base)?;
                let addr = effective_address(base, offset);
                let value = load_value(memory, width, addr)?;
                registers.write(dst, value)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: base,
                    src2_val: 0,
                    dst_val: value,
                }
            }
            Instruction::Branch {
                src1,
                src2,
                cond,
                offset,
            } => {
                let (a, b) = (registers.read(src1)?, registers.read(src2)?);
                let new_pc = if cond.apply(a, b) {
                    jump_target(pc, pc_relative(pc, offset))?
                } else {
                    pc.wrapping_add(REGULAR_PC_UPDATE)
                };
                Log {
                    current_pc: pc,
                    next_pc: new_pc,
                    src1_val: a,
                    src2_val: b,
                    dst_val: 0,
                }
            }
            Instruction::LoadUpperImm { dst, imm } => {
                let value = lui_value(imm);
                registers.write(dst, value)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: 0,
                    src2_val: 0,
                    dst_val: value,
                }
            }
            Instruction::AddUpperImmToPc { dst, imm } => {
                let value = auipc_value(pc, imm);
                registers.write(dst, value)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: 0,
                    src2_val: 0,
                    dst_val: value,
                }
            }
            Instruction::Arith {
                dst,
                src1,
                src2,
                op,
            } => {
                let a = registers.read(src1)?;
                let b = registers.read(src2)?;
                let res = op.apply(a as i64, b as i64) as u64;
                registers.write(dst, res)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: a,
                    src2_val: b,
                    dst_val: res,
                }
            }
            Instruction::ArithW {
                dst,
                src1,
                src2,
                op,
            } => {
                // W-suffix: operate on lower 32 bits, sign-extend result to 64 bits.
                // Log must store RAW register values (full 64 bits) for the prover's
                // MEMW register chain. Truncation to i32 is only for ALU computation.
                let raw_src1 = registers.read(src1)?;
                let raw_src2 = registers.read(src2)?;
                let a = raw_src1 as i32;
                let b = raw_src2 as i32;
                let res32 = op.apply_word(a, b)?;
                let res = res32 as i64 as u64; // Sign-extend to 64 bits
                registers.write(dst, res)?;
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: raw_src1,
                    src2_val: raw_src2,
                    dst_val: res,
                }
            }
            // A trap stops the run where a RISC-V machine would: no state
            // changes, and no proof steps through it (no DECODE row).
            Instruction::Trap { word } => return Err(ExecutionError::Trap { pc, word }),
            Instruction::EcallEbreak => {
                let syscall_number_raw = registers.read(17)?; // a7
                let syscall_number = SyscallNumbers::try_from(syscall_number_raw)
                    .map_err(|_| ExecutionError::UnknownSyscall(syscall_number_raw))?;
                // The log and the `x10` write-back, from the registers before
                // the call: one statement of them, the lean stream's replay's
                // too (`ecall_log`). The arms below run the call and its checks.
                let made = ecall_log(pc, &registers.to_array());
                match syscall_number {
                    SyscallNumbers::Print => {
                        // print
                        // For now this is just a mechanism to print
                        // It is not the correct implementation of ecall/ebreak
                        let pointer = registers.read(10)?;
                        let len = registers.read(11)?;
                        let bytes = memory.load_bytes(pointer, len)?;
                        let value =
                            str::from_utf8(&bytes).map_err(|_| ExecutionError::IncorrectMessage)?;
                        println!("PRINT VM: {}", value);
                    }
                    SyscallNumbers::Panic => {
                        // panic
                        let pointer = registers.read(10)?;
                        let len = registers.read(11)?;
                        let bytes = memory.load_bytes(pointer, len)?;
                        let value =
                            str::from_utf8(&bytes).map_err(|_| ExecutionError::IncorrectMessage)?;
                        return Err(ExecutionError::Panic(value.to_owned()));
                    }
                    SyscallNumbers::Commit => {
                        // commit: write(fd, buf_addr, count) per POSIX convention
                        // x10 = fd (must be 1 for stdout) on the way in, and the
                        //       number of bytes written on the way out
                        // x11 = buf_addr (buffer address in memory)
                        // x12 = count (number of bytes to write)
                        let fd = registers.read(10)?;
                        if fd != 1 {
                            return Err(ExecutionError::InvalidCommitFd(fd));
                        }
                        let buf_addr = registers.read(11)?;
                        let count = registers.read(12)?;
                        memory.commit_public_output(buf_addr, count)?;
                        // `write(2)` returns the byte count in A0, and `copy:c:read_fd`
                        // proves that write-back happened. Without it the executor's
                        // register file keeps `fd` where the AIR says `count` is, and
                        // the next instruction to read A0 without first writing it
                        // emits a register token COPY never produced — an honest
                        // program that the prover cannot prove.
                        // (`ecall_log` gives x10 = count, written below.)
                    }
                    SyscallNumbers::Keccak256 => {
                        // Keccak-256 of [x10, x10 + x11) written to [x12, x12 + 32).
                        // See KECCAK256_SYSCALL_NUMBER for the ABI.
                        let ptr = registers.read(10)?;
                        let len = registers.read(11)?;
                        let out = registers.read(12)?;
                        if !keccak256_addresses_ok(ptr, len, out) {
                            return Err(ExecutionError::Keccak256AddressOverflow { ptr, len, out });
                        }
                        let input = memory.load_bytes(ptr, len)?;
                        let digest = keccak256_digest(&input);
                        for (k, chunk) in digest.chunks_exact(8).enumerate() {
                            let lane = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
                            memory.store_doubleword(out + 8 * k as u64, lane)?;
                        }
                        // The permutation count (KECCAK rows) for the counters, and
                        // the input address (its alignment decides which memory
                        // table the chip's reads land in). Inert for the CPU row:
                        // `EcallEbreak` writes no register, and the trace builder
                        // recovers x10..x12 from the register state, like ECREC.
                    }
                    SyscallNumbers::Ecrec => {
                        // ECREC(-12): ECDSA public-key recovery on secp256k1.
                        // x10 = addr to write the key (Q.x, Q.y, 32 bytes big-endian each)
                        // and the status doubleword; x11 = addr of the signature r ‖ s
                        // (64 bytes, big-endian each); x12 = addr of the message hash
                        // (32 bytes big-endian); x13 = the parity of R's y (0 or 1).
                        // Status 0: the key. Status 2: no key exists (the key bytes are
                        // zero). Status 1: the call bailed (the key bytes are zero) and
                        // the guest recovers the key itself; see `ecsm::ecrec` for
                        // exactly when this executor bails (r or s outside [1, N)).
                        // The contract is wider than this executor: the AIR lets a
                        // prover bail on any call, a valid signature included, so
                        // status 1 means "recompute in software", never "invalid"
                        // (the ECREC AIR's module doc; `syscalls::ecrecover`).
                        let addr_out = registers.read(10)?;
                        let addr_sig = registers.read(11)?;
                        let addr_msg = registers.read(12)?;
                        let parity = registers.read(13)?;
                        if !addr_limb_ok(addr_out, ECREC_OUT_BYTES - 1)
                            || !addr_limb_ok(addr_sig, 63)
                            || !addr_limb_ok(addr_msg, 31)
                        {
                            return Err(ExecutionError::EcrecAddressOverflow);
                        }
                        // The signature and the hash may overlap: the AIR reads the
                        // signature's words at T and the hash's at T + 1, so a shared
                        // word is read twice and both reads see memory as it is.
                        if parity > 1 {
                            return Err(ExecutionError::EcrecParityOutOfRange(parity));
                        }
                        // The three operands are 8-aligned: a prover that checks memory
                        // by aligned words takes each doubleword as one word. This is a
                        // rule on the guest (its wrapper takes the software path on an
                        // unaligned operand), never what a proof's soundness rests on.
                        if [addr_out, addr_sig, addr_msg]
                            .iter()
                            .any(|addr| !addr.is_multiple_of(8))
                        {
                            return Err(ExecutionError::EcrecMisaligned);
                        }
                        let mut sig = [0u8; 64];
                        for i in 0..8u64 {
                            let dw = memory.load_doubleword(addr_sig + 8 * i)?;
                            sig[8 * i as usize..8 * i as usize + 8]
                                .copy_from_slice(&dw.to_le_bytes());
                        }
                        let mut msg = [0u8; 32];
                        for i in 0..4u64 {
                            let dw = memory.load_doubleword(addr_msg + 8 * i)?;
                            msg[8 * i as usize..8 * i as usize + 8]
                                .copy_from_slice(&dw.to_le_bytes());
                        }
                        let mut out = [0u8; ECREC_OUT_BYTES as usize];
                        let answer = ecsm::ecrec_answer(&sig, &msg, parity as u8);
                        #[cfg(test)]
                        let answer = if ECREC_ALWAYS_BAILS.with(std::cell::Cell::get) {
                            ecsm::EcrecAnswer::Bail
                        } else {
                            answer
                        };
                        if let ecsm::EcrecAnswer::Key(x, y) = answer {
                            out[..32].copy_from_slice(&x);
                            out[32..64].copy_from_slice(&y);
                        }
                        out[64] = answer.status();
                        for i in 0..9u64 {
                            let mut dw = [0u8; 8];
                            dw.copy_from_slice(&out[8 * i as usize..8 * i as usize + 8]);
                            memory.store_doubleword(addr_out + 8 * i, u64::from_le_bytes(dw))?;
                        }
                    }
                    SyscallNumbers::Sha256 => {
                        // SHA256(-1): x10 = the state (32 bytes, replaced), x11 = one
                        // 64-byte block; both read before the state is written. See
                        // SHA256_SYSCALL_NUMBER for the ABI and the operand rules.
                        let state_addr = registers.read(10)?;
                        let block_addr = registers.read(11)?;
                        if !addr_limb_ok(state_addr, 31) || !addr_limb_ok(block_addr, 63) {
                            return Err(ExecutionError::Sha256AddressOverflow);
                        }
                        if !state_addr.is_multiple_of(8) || !block_addr.is_multiple_of(8) {
                            return Err(ExecutionError::Sha256Misaligned);
                        }
                        let mut block = [0u8; 64];
                        for i in 0..8u64 {
                            let dw = memory.load_doubleword(block_addr + 8 * i)?;
                            block[8 * i as usize..8 * i as usize + 8]
                                .copy_from_slice(&dw.to_le_bytes());
                        }
                        let mut state = [0u8; 32];
                        for i in 0..4u64 {
                            let dw = memory.load_doubleword(state_addr + 8 * i)?;
                            state[8 * i as usize..8 * i as usize + 8]
                                .copy_from_slice(&dw.to_le_bytes());
                        }
                        crate::sha256::compress(&mut state, &block);
                        for i in 0..4u64 {
                            let mut dw = [0u8; 8];
                            dw.copy_from_slice(&state[8 * i as usize..8 * i as usize + 8]);
                            memory.store_doubleword(state_addr + 8 * i, u64::from_le_bytes(dw))?;
                        }
                    }
                    SyscallNumbers::Arith256 => {
                        // ARITH256(-13): x10 = X's address (replaced by the result),
                        // x11 = Y's, x12 = the modulus's, x13 = the operation; see
                        // `crate::arith` for the layout and what it refuses.
                        crate::arith::run_call(
                            memory,
                            registers.read(10)?,
                            registers.read(11)?,
                            registers.read(12)?,
                            registers.read(13)?,
                        )
                        .map_err(ExecutionError::Arith256)?;
                    }
                    SyscallNumbers::Arith256Wide => {
                        // ARITH256_WIDE(-14): x10 = C's address (replaced by the low
                        // half), x11 = E's (the high half), x12 = X's, x13 = Y's.
                        crate::arith::run_wide_call(
                            memory,
                            registers.read(10)?,
                            registers.read(11)?,
                            registers.read(12)?,
                            registers.read(13)?,
                        )
                        .map_err(ExecutionError::Arith256)?;
                    }
                    SyscallNumbers::Arith256Div => {
                        // ARITH256_DIV(-15): x10 = N_hi's address (replaced by the
                        // quotient), x11 = N_lo's (the remainder), x12 = the divisor's.
                        crate::arith::run_div_call(
                            memory,
                            registers.read(10)?,
                            registers.read(11)?,
                            registers.read(12)?,
                        )
                        .map_err(ExecutionError::Arith256)?;
                    }
                    SyscallNumbers::Bn254 => {
                        // BN254(-17): x10 = R's address, x11 = P's, x12 = K's,
                        // x13 = the operation (1, multiply).
                        crate::bn254::run_call(
                            memory,
                            registers.read(10)?,
                            registers.read(11)?,
                            registers.read(12)?,
                            registers.read(13)?,
                        )
                        .map_err(ExecutionError::Bn254)?;
                    }
                    SyscallNumbers::Jumpdest => {
                        // JUMPDEST(-23): x10 = the bitmap's address, x11 = code
                        // byte 0's, x12 = the code's length; see `crate::jumpdest`.
                        crate::jumpdest::run_call(
                            memory,
                            registers.read(10)?,
                            registers.read(11)?,
                            registers.read(12)?,
                        )
                        .map_err(ExecutionError::Jumpdest)?;
                    }
                    SyscallNumbers::Blake2b => {
                        // BLAKE2B(-6): x10 = the 27-word block, h replaced; see
                        // `crate::blake2`.
                        crate::blake2::run_call(memory, registers.read(10)?)
                            .map_err(ExecutionError::Blake2b)?;
                    }
                    SyscallNumbers::Fp381
                    | SyscallNumbers::Fp2Bls381
                    | SyscallNumbers::Fp254
                    | SyscallNumbers::Fp2Bn254 => {
                        let field = crate::fp381::Field::from_syscall(syscall_number.raw())
                            .expect("field call");
                        crate::fp381::run_call(
                            memory,
                            field,
                            registers.read(10)?,
                            registers.read(11)?,
                            registers.read(12)?,
                            registers.read(13)?,
                        )
                        .map_err(ExecutionError::FieldCall)?;
                    }
                    SyscallNumbers::DmaMemcpy => {
                        // memcpy(dst = x10, src = x11, n = x12). Snapshot the input
                        // before writing, which also gives this ecall well-defined
                        // memmove semantics when the regions overlap. The COPY trace
                        // authenticates the same read-at-T/write-at-T+1 relation.
                        let dst = registers.read(10)?;
                        let src = registers.read(11)?;
                        let n = registers.read(12)?;
                        // The size cap and the end below 2^64 are host limits
                        // (see DMA_MEMCPY_MAX_BYTES); the AIR admits both.
                        if n > DMA_MEMCPY_MAX_BYTES {
                            return Err(ExecutionError::DmaChunkTooLarge(n));
                        }
                        dst.checked_add(n).ok_or(MemoryError::AddressOverflow)?;
                        src.checked_add(n).ok_or(MemoryError::AddressOverflow)?;
                        if n > 0 && dma_first_source_word(src, dst).is_none() {
                            return Err(ExecutionError::DmaSourceBelowZero { src, dst });
                        }

                        // The fixed-size scratch avoids a heap allocation on every
                        // hot-path ecall while preserving snapshot semantics.
                        let mut bytes = [0u8; DMA_MEMCPY_MAX_BYTES as usize];
                        let bytes = &mut bytes[..n as usize];
                        if memory.dma_bulk() {
                            // The whole source, then the whole destination: the
                            // bytes and the words marked written are the byte
                            // loop's below.
                            memory.read_range(src, bytes);
                            memory.write_range(dst, bytes);
                        } else {
                            for (i, byte) in bytes.iter_mut().enumerate() {
                                *byte = memory.load_byte(src + i as u64);
                            }
                            for (i, &byte) in bytes.iter().enumerate() {
                                memory.store_byte(dst + i as u64, byte);
                            }
                        }
                    }
                    SyscallNumbers::DmaMemset => {
                        // memset(dst = x10, src = x11, n = x12) — a *propagating* copy,
                        // not a fill. The stub seeds the first eight bytes with an
                        // ordinary store and calls with `dst = seed_end`,
                        // `src = seed_start`, so this is a plain overlapping memmove
                        // and only the timestamp order distinguishes it: the accelerator
                        // writes at T and reads at T+1, so each step observes the
                        // previous step's write and the seed propagates across the range.
                        // A forward byte walk is exactly that semantics.
                        let dst = registers.read(10)?;
                        let src = registers.read(11)?;
                        let n = registers.read(12)?;
                        // Host limits, as memcpy's (see DMA_MEMCPY_MAX_BYTES).
                        if n > DMA_MEMCPY_MAX_BYTES {
                            return Err(ExecutionError::DmaChunkTooLarge(n));
                        }
                        dst.checked_add(n).ok_or(MemoryError::AddressOverflow)?;
                        src.checked_add(n).ok_or(MemoryError::AddressOverflow)?;

                        // The operand contract, enforced unconditionally so that the
                        // executions this accepts are exactly the ones the AIR can
                        // prove. COPY_W's gap constraints take the source key's carry
                        // into the high word, so a range whose low limb carries into the
                        // high one is provable and needs no guard of its own here.
                        if src.checked_add(DMA_MEMSET_GAP) != Some(dst) {
                            return Err(ExecutionError::DmaMemsetBadGap { src, dst });
                        }

                        if memory.dma_bulk() {
                            // With `dst = src + 8` the forward byte walk below
                            // reads, at step `i >= 8`, the byte it wrote at step
                            // `i - 8`: the destination is the first
                            // `min(n, 8)` source bytes repeated. Those are read
                            // before any write, then the range is written once.
                            let mut seed = [0u8; DMA_MEMSET_GAP as usize];
                            let seed_len = n.min(DMA_MEMSET_GAP) as usize;
                            memory.read_range(src, &mut seed[..seed_len]);
                            let mut bytes = [0u8; DMA_MEMCPY_MAX_BYTES as usize];
                            let bytes = &mut bytes[..n as usize];
                            for (i, byte) in bytes.iter_mut().enumerate() {
                                *byte = seed[i % DMA_MEMSET_GAP as usize];
                            }
                            memory.write_range(dst, bytes);
                        } else {
                            for i in 0..n {
                                let byte = memory.load_byte(src + i);
                                memory.store_byte(dst + i, byte);
                            }
                        }
                    }
                    SyscallNumbers::Halt => {
                        // halt: `ecall_log` sets the next pc to 0 and logs a7.
                    }
                    SyscallNumbers::Bswap64 => {
                        // `ecall_log` gives x10 = x10.swap_bytes(), written below.
                    }
                }
                // Every call `ecall_log` gives no log for has returned its
                // error above.
                let Some((log, x10)) = made else {
                    return Err(ExecutionError::UnknownSyscall(syscall_number_raw));
                };
                if let Some(value) = x10 {
                    registers.write(10, value)?;
                }
                log
            }
            Instruction::Fence => {
                // FENCE is a memory barrier - in single-threaded, in-order execution it's a no-op
                Log {
                    current_pc: pc,
                    next_pc: pc + REGULAR_PC_UPDATE,
                    src1_val: 0,
                    src2_val: 0,
                    dst_val: 0,
                }
            }
        })
    }
}

/// The log an ECALL at `pc` writes when it succeeds on the registers `regs`
/// (as they stand before it), and the value it writes to `x10` (the commit's
/// byte count; no other ECALL writes a register), from the registers alone:
/// the ECALL arm of [`Instruction::execute`] logs and writes back exactly
/// this, and the lean stream's replay re-makes it. `None` for a number no
/// ECALL accepts (and print's sibling panic), or DMA operands it refuses.
/// Nothing is checked or run: the arm runs the call and its checks, and a
/// replay re-runs a cycle the executor already ran.
pub fn ecall_log(pc: u64, regs: &[u64; 32]) -> Option<(Log, Option<u64>)> {
    let number = regs[17];
    let r = |reg: usize| regs[reg];
    let next_pc = pc.wrapping_add(REGULAR_PC_UPDATE);
    let (src2_val, dst_val, x10) = match SyscallNumbers::try_from(number).ok()? {
        SyscallNumbers::Print => (0, 0, None),
        SyscallNumbers::Panic => return None,
        SyscallNumbers::Halt => {
            let log = Log {
                current_pc: pc,
                next_pc: 0,
                src1_val: number,
                src2_val: 0,
                dst_val: 0,
            };
            return Some((log, None));
        }
        SyscallNumbers::Commit => (r(11), r(12), Some(r(12))),
        SyscallNumbers::Keccak256 => (keccak256_blocks(r(11)), r(10), None),
        SyscallNumbers::Ecrec
        | SyscallNumbers::Arith256
        | SyscallNumbers::Arith256Wide
        | SyscallNumbers::Arith256Div
        | SyscallNumbers::Bn254
        | SyscallNumbers::Fp381
        | SyscallNumbers::Fp2Bls381
        | SyscallNumbers::Fp254
        | SyscallNumbers::Fp2Bn254 => (r(11), r(12), None),
        SyscallNumbers::Sha256 => (r(10), r(11), None),
        // The block's address; no second operand.
        SyscallNumbers::Blake2b => (r(10), 0, None),
        // The call's rows (bitmap words) and its byte count, for the counters.
        SyscallNumbers::Jumpdest => (crate::jumpdest::bitmap_words(r(12)), r(12), None),
        // The value before and after; the swapped value is x10's write-back.
        SyscallNumbers::Bswap64 => (r(10), r(10).swap_bytes(), Some(r(10).swap_bytes())),
        SyscallNumbers::DmaMemcpy | SyscallNumbers::DmaMemset => {
            let n = r(12);
            if n > DMA_MEMCPY_MAX_BYTES {
                return None;
            }
            (copy_trace_rows(r(11), r(10), n, false), n, None)
        }
    };
    let log = Log {
        current_pc: pc,
        next_pc,
        src1_val: number,
        src2_val,
        dst_val,
    };
    Some((log, x10))
}

impl ArithOp {
    /// 64-bit arithmetic operations (RV64I base)
    #[inline(always)]
    pub(crate) fn apply(&self, a: i64, b: i64) -> i64 {
        match self {
            ArithOp::Add => a.wrapping_add(b),
            ArithOp::Sub => a.wrapping_sub(b),
            ArithOp::Xor => a ^ b,
            ArithOp::Or => a | b,
            ArithOp::And => a & b,
            // RV64: shift amount is 6 bits (0-63)
            ArithOp::ShiftLeftLogical => a.wrapping_shl((b as u32) & 0x3F),
            ArithOp::ShiftRightLogical => ((a as u64).wrapping_shr((b as u32) & 0x3F)) as i64,
            ArithOp::ShiftRightArith => a.wrapping_shr((b as u32) & 0x3F),
            ArithOp::SetLessThan => (a < b) as i64,
            ArithOp::SetLessThanU => ((a as u64) < (b as u64)) as i64,
            // RV64: 64×64 multiplication
            ArithOp::Mul => a.wrapping_mul(b),
            ArithOp::MulHigh => (((a as i128).wrapping_mul(b as i128)) >> 64) as i64,
            ArithOp::MulHighSignedUnsigned => {
                (((a as i128).wrapping_mul(b as u64 as i128)) >> 64) as i64
            }
            ArithOp::MulHighUnsigned => {
                (((a as u64 as u128).wrapping_mul(b as u64 as u128)) >> 64) as i64
            }
            // RV64: 64÷64 division
            ArithOp::Div => {
                if b == 0 {
                    -1i64
                } else {
                    a.wrapping_div(b)
                }
            }
            ArithOp::DivUnsigned => {
                if b == 0 {
                    u64::MAX as i64
                } else {
                    (a as u64).wrapping_div(b as u64) as i64
                }
            }
            ArithOp::Remainder => {
                if b == 0 {
                    a
                } else {
                    a.wrapping_rem(b)
                }
            }
            ArithOp::RemainderUnsigned => {
                if b == 0 {
                    a
                } else {
                    (a as u64).wrapping_rem(b as u64) as i64
                }
            }
        }
    }

    /// 32-bit arithmetic operations with sign extension (RV64 W-suffix)
    #[inline(always)]
    pub(crate) fn apply_word(&self, a: i32, b: i32) -> Result<i32, ExecutionError> {
        Ok(match self {
            ArithOp::Add => a.wrapping_add(b),
            ArithOp::Sub => a.wrapping_sub(b),
            // W-suffix shifts use 5-bit shift amount
            ArithOp::ShiftLeftLogical => a.wrapping_shl((b as u32) & 0x1F),
            ArithOp::ShiftRightLogical => ((a as u32).wrapping_shr((b as u32) & 0x1F)) as i32,
            ArithOp::ShiftRightArith => a.wrapping_shr((b as u32) & 0x1F),
            // MULW: 32×32→32 (low bits), sign-extend
            ArithOp::Mul => a.wrapping_mul(b),
            // DIVW: 32÷32
            ArithOp::Div => {
                if b == 0 {
                    -1i32
                } else {
                    a.wrapping_div(b)
                }
            }
            ArithOp::DivUnsigned => {
                if b == 0 {
                    u32::MAX as i32
                } else {
                    (a as u32).wrapping_div(b as u32) as i32
                }
            }
            ArithOp::Remainder => {
                if b == 0 {
                    a
                } else {
                    a.wrapping_rem(b)
                }
            }
            ArithOp::RemainderUnsigned => {
                if b == 0 {
                    a
                } else {
                    (a as u32).wrapping_rem(b as u32) as i32
                }
            }
            // These operations are not valid for W-suffix instructions
            _ => return Err(ExecutionError::InvalidWSuffixOperation(*self)),
        })
    }
}

impl Comparison {
    #[inline(always)]
    pub(crate) fn apply(&self, a: u64, b: u64) -> bool {
        match self {
            Comparison::Equal => a == b,
            Comparison::NotEqual => a != b,
            Comparison::LessThan => (a as i64) < (b as i64),
            Comparison::GreaterOrEqual => (a as i64) >= (b as i64),
            Comparison::LessThanUnsigned => a < b,
            Comparison::GreaterOrEqualUnsigned => a >= b,
        }
    }
}

#[derive(thiserror::Error, Debug)]
pub enum ExecutionError {
    #[error("Sub immediate instruction is not supported")]
    SubImmNotSupported,
    #[error("Store bytes unsigned instruction is not supported")]
    StoreBytesUnsignedNotSupported,
    #[error("Store half unsigned instruction is not supported")]
    StoreHalfUnsignedNotSupported,
    #[error("Store word unsigned instruction is not supported")]
    StoreWordUnsignedNotSupported,
    #[error("Memory error: {0}")]
    MemoryError(#[from] crate::vm::memory::MemoryError),
    #[error("Register error: {0}")]
    RegisterError(#[from] crate::vm::registers::RegisterError),
    #[error("Unknown syscall number: {0}")]
    UnknownSyscall(u64),
    #[error(
        "trap at {pc:#x}: {word:#010x} is a SYSTEM word other than ECALL (unimp, a CSR access, \
         EBREAK, ...), which stops the run"
    )]
    Trap { pc: u64, word: u32 },
    #[error(
        "the instruction at {pc:#x} leads to pc 0 without the halt call (only HALT ends a run)"
    )]
    ExitWithoutHalt { pc: u64 },
    #[error("Panic called with message: {0}")]
    Panic(String),
    #[error("Incorrect message encoding")]
    IncorrectMessage,
    #[error("Invalid W-suffix operation: {0:?}")]
    InvalidWSuffixOperation(ArithOp),
    #[error("Invalid commit fd: expected 1 (stdout), got {0}")]
    InvalidCommitFd(u64),
    #[error(
        "Keccak-256 operands cross a 2^32 address-word boundary: ptr {ptr:#x}, len {len}, out {out:#x}"
    )]
    Keccak256AddressOverflow { ptr: u64, len: u64, out: u64 },
    #[error("ECREC address range overflows the lower 32-bit limb")]
    EcrecAddressOverflow,
    #[error("ECREC parity must be 0 or 1, got {0}")]
    EcrecParityOutOfRange(u64),
    #[error("ECREC operands must be 8-aligned")]
    EcrecMisaligned,
    #[error("SHA256 operand range overflows the lower 32-bit limb")]
    Sha256AddressOverflow,
    #[error("SHA256 operands must be 8-aligned")]
    Sha256Misaligned,
    #[error("DMA chunk has {0} bytes; maximum per ecall is {DMA_MEMCPY_MAX_BYTES}")]
    DmaChunkTooLarge(u64),
    #[error("DMA memset needs dst == src + {DMA_MEMSET_GAP}; got src {src:#x}, dst {dst:#x}")]
    DmaMemsetBadGap { src: u64, dst: u64 },
    #[error("DMA memcpy from {src:#x} to {dst:#x} reads a source word below address 0")]
    DmaSourceBelowZero { src: u64, dst: u64 },
    #[error("{0}")]
    Arith256(crate::arith::ArithRefusal),
    #[error("{0}")]
    FieldCall(crate::fp381::FieldRefusal),
    #[error("{0}")]
    Bn254(crate::bn254::Bn254Refusal),
    #[error("{0}")]
    Jumpdest(crate::jumpdest::JumpdestRefusal),
    #[error("{0}")]
    Blake2b(crate::blake2::Blake2Refusal),
}

// =============================================================================
// Keccak-f[1600] permutation
// =============================================================================

/// Round constants for Keccak-f[1600] (24 rounds).
pub const KECCAK_RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

/// Rotation offsets R[x][y] for the rho step of Keccak-f[1600].
pub const KECCAK_RHO: [[u32; 5]; 5] = [
    [0, 36, 3, 41, 18],
    [1, 44, 10, 45, 2],
    [62, 6, 43, 15, 61],
    [28, 55, 25, 21, 56],
    [27, 20, 39, 8, 14],
];

/// Apply the Keccak-f[1600] permutation (24 rounds) to a 25-word state.
///
/// The state is indexed as `state[x + 5*y]` where `x, y ∈ {0..4}`.
pub fn keccak_f1600(state: &mut [u64; 25]) {
    for &rc in &KECCAK_RC {
        // θ (theta)
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        for x in 0..5 {
            for y in 0..5 {
                state[x + 5 * y] ^= d[x];
            }
        }

        // ρ (rho) and π (pi)
        let mut b = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                b[y + 5 * ((2 * x + 3 * y) % 5)] = state[x + 5 * y].rotate_left(KECCAK_RHO[x][y]);
            }
        }

        // χ (chi)
        for x in 0..5 {
            for y in 0..5 {
                state[x + 5 * y] =
                    b[x + 5 * y] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
            }
        }

        // ι (iota)
        state[0] ^= rc;
    }
}
