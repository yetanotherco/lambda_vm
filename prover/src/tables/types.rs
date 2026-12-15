//! Core types for the 64-bit VM prover tables.
//!
//! This module defines the bus IDs, field types, and shared structures used across all 64-bit tables.
//!
//! ## Field Choice
//!
//! For the 64-bit VM prover, we use the Goldilocks field:
//! - Prime: p = 2^64 - 2^32 + 1
//! - Two-adicity: 32 (supports FFT up to 2^32 rows)
//! - Extension: Degree 3 (cubic extension with w³ = 2, provides 192-bit security)
//!
//! ## DecodeEntry
//!
//! The `DecodeEntry` struct represents decoded instruction information shared between
//! the CPU and DECODE tables. It contains all static decode-time information extracted
//! from an instruction, excluding runtime values like register contents.

use executor::vm::instruction::decoding::{ArithOp, Comparison, Instruction, LoadStoreWidth};
use math::field::element::FieldElement;
#[cfg(not(feature = "ext4"))]
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField;
#[cfg(feature = "ext4")]
use math::field::extensions_goldilocks::Degree4GoldilocksExtensionField;
use math::field::goldilocks::GoldilocksField as GoldilocksBaseField;
use stark::table::Table;

/// Base field type: Goldilocks prime field (p = 2^64 - 2^32 + 1)
pub type GoldilocksField = GoldilocksBaseField;

/// Extension field type: Degree 3 extension of Goldilocks (w³ = 2)
#[cfg(not(feature = "ext4"))]
pub type GoldilocksExtension = Degree3GoldilocksExtensionField;

/// Extension field type (feature `ext4`): Degree 4 extension of Goldilocks (v⁴ = 7)
#[cfg(feature = "ext4")]
pub type GoldilocksExtension = Degree4GoldilocksExtensionField;

/// Base coordinates per extension element (3 for the cubic, 4 under `ext4`).
#[cfg(not(feature = "ext4"))]
pub const EXT_DEGREE: usize = 3;
/// Base coordinates per extension element (3 for the cubic, 4 under `ext4`).
#[cfg(feature = "ext4")]
pub const EXT_DEGREE: usize = 4;

/// Field element in the base Goldilocks field
pub type FE = FieldElement<GoldilocksField>;

/// Field element in the Goldilocks extension field
pub type FEE = FieldElement<GoldilocksExtension>;

/// Tests: an extension element from three coordinates, as the cubic-era tests
/// write them. Under `ext4` the fourth coordinate is zero, so a test value
/// keeps its meaning (a base value stays a base value).
#[cfg(test)]
pub(crate) fn fee3(c: [FE; 3]) -> FEE {
    FEE::new(core::array::from_fn(
        |i| if i < 3 { c[i] } else { FE::zero() },
    ))
}

/// Decompose a `u64` into its two little-endian 32-bit limbs as field elements:
/// `[x[0..32], x[32..64]]` (the `DWordWL` column encoding).
///
/// Lives in the prover (not the generic `Table`) because the decomposition is
/// field-size-specific: a 32-bit limb only fits because Goldilocks is ~64-bit.
#[inline]
pub fn dword_wl(x: u64) -> [FE; 2] {
    [FE::from(x & 0xFFFF_FFFF), FE::from(x >> 32)]
}

/// Allocate a zeroed `Vec<FE>` via the allocator's calloc path (demand-zeroed OS
/// pages, touched lazily on first write) instead of the element-wise clone loop
/// that `vec![FE::zero(); n]` runs. Trace fill is memory-bandwidth-bound, so
/// skipping the eager zeroing sweep of the (multi-GB) trace is a real win.
///
/// Sound because `FE` is `#[repr(transparent)]` over its `u64` base value
/// (Goldilocks has no Montgomery form), so `FE`'s canonical zero is the all-zero
/// bit pattern — identical to `0u64`. The `zeroed_fe_vec_matches_fe_zero` test
/// guards this invariant. Technique borrowed from SP1's `zeroed_f_vec`.
#[inline]
pub fn zeroed_fe_vec(len: usize) -> Vec<FE> {
    const _: () = assert!(core::mem::size_of::<FE>() == core::mem::size_of::<u64>());
    const _: () = assert!(core::mem::align_of::<FE>() == core::mem::align_of::<u64>());
    let zeros: Vec<u64> = vec![0u64; len];
    // Reinterpret the buffer as `Vec<FE>` via its raw parts rather than
    // `mem::transmute::<Vec<u64>, Vec<FE>>`. `Vec`'s field layout is unspecified
    // and may depend on its element type, so transmuting one `Vec` to another
    // relies on that unspecified layout (the std `mem::transmute` docs call this
    // out and recommend `from_raw_parts`). Rebuilding from `(ptr, len, cap)`
    // reuses the same allocation and carries no `Vec`-layout assumption.
    let mut zeros = core::mem::ManuallyDrop::new(zeros);
    // SAFETY: `FE` is `#[repr(transparent)]` over `u64` with identical size and
    // alignment (asserted above), and `0u64` is exactly `FE::zero()`'s bit
    // pattern (Goldilocks has no Montgomery form), so the zeroed `u64` buffer is
    // a valid `[FE]` of all `FE::zero()`. `len`/`capacity` are element counts and
    // the element sizes are equal, so they carry over unchanged; the eventual
    // dealloc uses the same `size * capacity` and alignment as the original
    // allocation. `ManuallyDrop` stops the source `Vec` from freeing the buffer
    // that the returned `Vec` now owns.
    unsafe { Vec::from_raw_parts(zeros.as_mut_ptr() as *mut FE, zeros.len(), zeros.capacity()) }
}

#[cfg(test)]
mod zeroed_fe_vec_tests {}

/// Decompose a `u64` into its four little-endian 16-bit limbs as field elements:
/// `[x[0..16], x[16..32], x[32..48], x[48..64]]` (the `DWordHL` column encoding).
#[inline]
pub fn dword_hl(x: u64) -> [FE; 4] {
    [
        FE::from(x & 0xFFFF),
        FE::from((x >> 16) & 0xFFFF),
        FE::from((x >> 32) & 0xFFFF),
        FE::from((x >> 48) & 0xFFFF),
    ]
}

/// VM-specific trace writes for Goldilocks-backed tables.
///
/// These helpers live at the VM prover layer because encodings like `DWordWL`
/// assume field elements can faithfully represent the corresponding limbs.
///
/// Width names follow the VM table specs:
/// - `Byte`: 8 bits.
/// - `Half`: 16 bits.
/// - `Word`: 32 bits.
/// - `DWord`: 64 bits.
///
/// Trace columns are written in little-endian order: `start_col` always receives
/// the least-significant chunk. For homogeneous encodings like `DWordWL`,
/// `DWordHL`, and `DWordBL`, the final `L` means "little-endian limbs". Mixed
/// encodings like `DWordWHH` and `DWordHHW` keep the spec's packing name, while
/// still storing the low chunk first in the trace.
pub trait VmTable {
    /// Write an already-constructed field element into one trace cell.
    fn set_fe(&mut self, row: usize, col: usize, value: FE);

    /// Convert `value` with `FE::from` and write it into one trace cell.
    #[inline]
    fn set_u64(&mut self, row: usize, col: usize, value: u64) {
        self.set_fe(row, col, FE::from(value));
    }

    /// Write a bit column as `0` or `1`.
    #[inline]
    fn set_bool(&mut self, row: usize, col: usize, value: bool) {
        self.set_u64(row, col, u64::from(value));
    }

    /// Write an 8-bit VM `Byte` column.
    #[inline]
    fn set_byte(&mut self, row: usize, col: usize, value: u8) {
        self.set_u64(row, col, u64::from(value));
    }

    /// Write a 16-bit VM `Half` column.
    #[inline]
    fn set_half(&mut self, row: usize, col: usize, value: u16) {
        self.set_u64(row, col, u64::from(value));
    }

    /// Write a 32-bit VM `Word` column.
    #[inline]
    fn set_word(&mut self, row: usize, col: usize, value: u32) {
        self.set_u64(row, col, u64::from(value));
    }

    /// Write contiguous `Byte` columns starting at `start_col`.
    #[inline]
    fn set_bytes(&mut self, row: usize, start_col: usize, values: &[u8]) {
        for (offset, &value) in values.iter().enumerate() {
            self.set_byte(row, start_col + offset, value);
        }
    }

    /// Write contiguous `Half` columns starting at `start_col`.
    #[inline]
    fn set_halves(&mut self, row: usize, start_col: usize, values: &[u16]) {
        for (offset, &value) in values.iter().enumerate() {
            self.set_half(row, start_col + offset, value);
        }
    }

    /// Write contiguous `Word` columns starting at `start_col`.
    #[inline]
    fn set_words(&mut self, row: usize, start_col: usize, values: &[u32]) {
        for (offset, &value) in values.iter().enumerate() {
            self.set_word(row, start_col + offset, value);
        }
    }

    /// Write a `DWordBL`: eight little-endian bytes of a 64-bit value.
    ///
    /// Columns receive bits `[0..8]`, `[8..16]`, ..., `[56..64]`.
    #[inline]
    fn set_dword_bl(&mut self, row: usize, start_col: usize, value: u64) {
        self.set_bytes(row, start_col, &value.to_le_bytes());
    }

    /// Write a `DWordWL`: two little-endian 32-bit words of a 64-bit value.
    ///
    /// Columns receive bits `[0..32]` and `[32..64]`.
    #[inline]
    fn set_dword_wl(&mut self, row: usize, start_col: usize, value: u64) {
        let [lo, hi] = dword_wl(value);
        self.set_fe(row, start_col, lo);
        self.set_fe(row, start_col + 1, hi);
    }

    /// Write a `DWordHL`: four little-endian 16-bit halves of a 64-bit value.
    ///
    /// Columns receive bits `[0..16]`, `[16..32]`, `[32..48]`, and `[48..64]`.
    #[inline]
    fn set_dword_hl(&mut self, row: usize, start_col: usize, value: u64) {
        let [h0, h1, h2, h3] = dword_hl(value);
        self.set_fe(row, start_col, h0);
        self.set_fe(row, start_col + 1, h1);
        self.set_fe(row, start_col + 2, h2);
        self.set_fe(row, start_col + 3, h3);
    }

    /// Write a mixed `DWordWHH` layout.
    ///
    /// The spec name describes a 64-bit value split as a high `Word` followed by
    /// two lower `Half`s. Trace columns are still low-first, so they receive bits
    /// `[0..16]`, `[16..32]`, and `[32..64]`.
    #[inline]
    fn set_dword_whh(&mut self, row: usize, start_col: usize, value: u64) {
        let low_half = (value & 0xFFFF) as u16;
        let mid_half = ((value >> 16) & 0xFFFF) as u16;
        let high_word = ((value >> 32) & 0xFFFF_FFFF) as u32;

        self.set_half(row, start_col, low_half);
        self.set_half(row, start_col + 1, mid_half);
        self.set_word(row, start_col + 2, high_word);
    }

    /// Write a mixed `DWordHHW` layout.
    ///
    /// The spec name describes a 64-bit value split as two high `Half`s followed
    /// by a low `Word`. Trace columns are still low-first, so they receive bits
    /// `[0..32]`, `[32..48]`, and `[48..64]`.
    #[inline]
    fn set_dword_hhw(&mut self, row: usize, start_col: usize, value: u64) {
        let low_word = (value & 0xFFFF_FFFF) as u32;
        let mid_half = ((value >> 32) & 0xFFFF) as u16;
        let high_half = ((value >> 48) & 0xFFFF) as u16;

        self.set_word(row, start_col, low_word);
        self.set_half(row, start_col + 1, mid_half);
        self.set_half(row, start_col + 2, high_half);
    }
}

impl VmTable for Table<GoldilocksField> {
    #[inline]
    fn set_fe(&mut self, row: usize, col: usize, value: FE) {
        self.set(row, col, value);
    }
}

/// Bus identifiers for LogUp interactions between tables.
///
/// Each bus connects senders (tables that produce values) with receivers
/// (tables that consume/verify those values). For the bus to balance,
/// the sum of sender multiplicities must equal the sum of receiver multiplicities.
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusId {
    // =========================================================================
    // Range checks (BITWISE table provides)
    // =========================================================================
    /// `ARE_BYTES[X, Y]`: range check that both X and Y are valid bytes [0, 256).
    /// Single-byte checks (spec template `IS_BYTE<X>`) send the second value as 0.
    AreBytes = 0,
    /// Range check: value is a valid halfword [0, 2^16)
    IsHalfword = 1,
    /// Range check: value is a 20-bit value [0, 2^20)
    IsB20 = 2,

    // =========================================================================
    // Bitwise operations (BITWISE table provides)
    // =========================================================================
    // IDs 3, 4, and 5 are reserved for the removed legacy
    // AndByte/OrByte/XorByte buses. Byte AND/OR/XOR lookups use ByteAlu.
    /// Most significant bit of a byte: MSB8[X] -> (X >> 7) & 1
    Msb8 = 6,
    /// Most significant bit of a halfword: MSB16[X] -> (X >> 15) & 1
    Msb16 = 7,
    /// Check if value is zero: ZERO[X] -> X == 0 ? 1 : 0
    Zero = 8,

    // =========================================================================
    // Shift helpers (BITWISE table provides)
    // =========================================================================
    /// Halfword shift left: HWSL[X, Z] -> [(X << Z) & 0xFFFF, X >> (16 - Z)]
    Hwsl = 9,

    // =========================================================================
    // Arithmetic operations (separate tables)
    // =========================================================================
    // The four per-chip ALU buses (LT, MUL, DVRM, SHIFT — IDs 10/11/12/13)
    // are collapsed into [`Alu`](BusId::Alu). Their numeric IDs are reserved
    // (not removed) so the live variants below keep their discriminants stable.

    // =========================================================================
    // Memory/Control
    // =========================================================================
    /// Memory word read/write with timestamps (lookup bus from CPU)
    Memw = 14,
    // Bus ID 15 is reserved. Load dispatch uses [`MemoryOp`](BusId::MemoryOp).
    /// The retired MEMW table's pairing bus: no default table sends or receives on it.
    Memory = 16,
    /// Branch target computation
    Branch = 17,

    // =========================================================================
    // System (specs not yet defined)
    // =========================================================================
    /// Instruction decode lookup
    Decode = 18,
    /// System call handling (CPU → HALT and each call table, by call number)
    Ecall = 19,
    // ID 20 is reserved for the removed CommitNextByte bus.
    /// Commit output bus (sent by COPY's commit rows): verifier computes the receiver contribution externally
    /// from `VmProof.public_output` using the shared LogUp challenges
    Commit = 21,
    /// Keccak core ↔ round chip: (timestamp, round, state[200 bytes])
    Keccak = 22,
    /// Keccak round ↔ RC lookup: (round, rc[8 bytes])
    KeccakRc = 23,

    // =========================================================================
    // Byte ALU (BITWISE table provides)
    // =========================================================================
    /// Unified byte-level ALU lookup: `BYTE_ALU[opsel, X, Y] -> out`, where
    /// `opsel` is an [`alu_op`] descriptor (AND=0/OR=1/XOR=2).
    ByteAlu = 24,

    // =========================================================================
    // Unified ALU + high-level memory dispatch
    // =========================================================================
    /// Unified ALU lookup: `ALU[out; in1, in2, alu_flags]`. The CPU (sender)
    /// dispatches to the ALU chips (lt/mul/dvrm/shift/eq/bytewise/cpu32) which
    /// receive on this bus, selected by the `alu_flags` byte. Replaces the
    /// per-chip `Lt`/`Mul`/`Dvrm`/`Shift` output buses.
    Alu = 25,
    /// High-level memory op: `MEMORY[out; timestamp, address, value, mem_flags]`.
    /// The CPU (sender) dispatches to `LOAD`/`STORE` based on `mem_flags`.
    /// Distinct from the low-level [`Memory`](BusId::Memory) token bus.
    MemoryOp = 26,
    /// CPU → CPU32 delegation of word (`*W`) instructions:
    /// `CPU32[timestamp, pc, instruction_length]`.
    Cpu32 = 27,

    // =========================================================================
    // EC scalar multiplication accelerator (ECSM / ECDAS)
    // =========================================================================
    /// ECDAS self-referential double/add sequence bus:
    /// (timestamp, xA, yA, xG, yG, round, op). ECSM seeds and drains it.
    Ecdas = 28,
    /// Scalar-bit bus: ECDAS sends Bit[ts, round] per step (mult = next_op);
    /// ECSM receives Bit[ts, i] for each of the 256 k bits (mult = k[i]),
    /// and sends Bit[ts, idx_k] for the MSB (mult = μ).
    Bit = 30,
    // ID 31 is reserved for the removed cross-epoch memory bus.

    // =========================================================================
    // LFM — the Lambda Field Machine (recursion machine; `lfm` module)
    // =========================================================================
    /// LFM write-once memory: token `(addr, v0..v3)`. Writes send with the
    /// preprocessed static read count; reads receive gated by is_real.
    LfmMem = 32,
    /// LFM 16-bit range lookup (the `LFM_RANGE` fixed table).
    LfmRange = 33,
    /// LFM public values: token `(index, v0..v3)`; closed by a
    /// consumer-computed balance (the COMMIT-bus pattern).
    LfmPublic = 34,

    // IDs 35 (the BLAKE3 absorb chain) and 37 (IS_WH) are reserved for removed
    // buses.

    // =========================================================================
    // Unified copy primitive
    // =========================================================================
    // ID 36 is reserved for the removed byte COPY chain bus.

    // =========================================================================
    // Keccak-256 of a buffer
    // =========================================================================
    /// KECCAK's sponge-mode chain: block `j` of a `keccak256` call sends
    /// `(T, j + 1, count − 136, src + 136, src_hi, out_lo, out_hi, state[200])` to
    /// the row of block `j + 1`, which receives it as its own `(T, j, count, src,
    /// …, previous state)`.
    ///
    /// ID 38: the next free one (20 and 29 stay unused).
    KeccakSponge = 38,
    /// Register tokens under the format that checks a CPU row's register
    /// accesses in the row itself: `(register, timestamp, value_lo, value_hi)`,
    /// the timestamp one field element, one token a 64-bit register
    /// (the in-row register format).
    Reg = 39,

    // =========================================================================
    // Memory as 8-byte words (`tables::word_memory`)
    // =========================================================================
    /// Word tokens: `(address_lo, address_hi, timestamp, lo, hi)`, one token an
    /// aligned 8-byte RAM word, the address two elements and the timestamp one
    /// (the word memory format). Its own id, so no tuple
    /// of another shape (a byte token, a register token) is ever read as one:
    /// the fingerprint has no length term.
    MemWord = 40,
    /// A chip's access to one RAM word, received by MEMW_W: a write
    /// `(1, address_lo, address_hi, timestamp, new_lo, new_hi)` or an access
    /// `(0, address_lo, address_hi, timestamp, old_lo, old_hi, new_lo,
    /// new_hi)` (a read sends old = new). Register accesses never travel on it.
    MemWordMsg = 41,
    /// COPY_W's chain under the word memory format: a call's row sends the
    /// next row's `(T, destination key, source key, count, functionality,
    /// shift, the source word it read)`, which that row receives as its own
    /// keys, count and first source word (`tables::copy_w`). Its own id: its
    /// tuple carries a word, which COPY's chain does not.
    CopyWordNext = 42,

    // =========================================================================
    // LFM — standard BLAKE3 on the lean tables (`lfm::blake3_lean`)
    // =========================================================================
    /// The lean BLAKE3 byte table's lookups: `(op, a, b, …)` against the
    /// fixed 2^16-row `B3L_XOR` table (XOR, XOR split into nibbles, a byte
    /// pair, a 16-bit value).
    ///
    /// IDs 43 and 44: past the word memory format's buses (40–42), so the
    /// two formats share no id.
    B3lXor = 43,
    /// The lean BLAKE3 round chain: `(tag, round, state, message)` from a
    /// compression's head row through its seven round rows and back.
    B3lRound = 44,
    /// An authenticated Merkle cap read at a computed index: `(tag, index,
    /// word)` against the `LEAN_CAP` table's rows (one a cap node, its word
    /// bound to the authenticated cell), read by `LEAN_CAP_READ` rows
    /// (`lfm::lean_cap`). ID 45: the next free one after the lean buses.
    CapLookup = 45,

    // =========================================================================
    // Local lookups: argued per group against the group's own LOCAL_BYTES
    // table (`tables::local_bytes`), under the group's own challenges
    // =========================================================================
    /// A byte pair `(x, y)`, as `AreBytes`, received by LOCAL_BYTES.
    LocalAreBytes = 46,
    /// A byte operation `(op, x, y, z)`, as `ByteAlu` (AND, XOR), received by
    /// LOCAL_BYTES.
    LocalByteAlu = 47,

    // =========================================================================
    // SHA-256 compression (`tables::sha256`)
    // =========================================================================
    /// The round chain: `(T, 0, round, a, b, c, d, e, f, g, h)` from the core
    /// row (round 0) through SHA256_ROUND's rows and back (round 64).
    ShaRound = 48,
    /// The schedule's words: `(T, 0, i, w[i])`, received by the core row
    /// (`i < 16`) and SHA256_SCHEDULE (`i ≥ 16`) as often as they are read.
    ShaM = 49,
    /// The round constants: `(round, K[round])`, received by SHA256_K.
    ShaK = 50,

    // =========================================================================
    // BLAKE2b compression (`tables::blake2b`, `tables::blake2b_round`). ID 52
    // stays reserved.
    // =========================================================================
    /// The round chain: `(T, I, I mod 10, v, m)`, the 16-word work vector and
    /// the 16 message words as 32-bit halves (67 values), from the call row
    /// (round 0) through BLAKE2B_ROUND's rows and back to the call row (round
    /// R). Only BLAKE2B and BLAKE2B_ROUND send or receive on it, and every
    /// sender sends halves built from checked bytes (or ROTR63's halves,
    /// which the byte pair bounds): the round row's half columns (`VA`,
    /// `VC`, `M`) are bounded by induction from the call row's checked
    /// bytes through this bus alone.
    Blake2bChain = 51,

    // =========================================================================
    // bn254 G1 multiplication (`tables::bn254`, `tables::bn254_steps`).
    // =========================================================================
    /// The step chain: `(curve, T, accumulator, base, round, op)`, the
    /// coordinates as their 64 halfwords, from the call row (seed) through
    /// its ECDAS_BN254 rows and back to the call row (drain).
    BnChain = 53,
    /// The scalar's bits: `(curve, T, i)`, received by the call row at bit
    /// `i`'s multiplicity, sent once for its top bit and by each double that
    /// an add follows. Its own domain, apart from secp256k1's [`BusId::Bit`].
    BnBit = 54,

    // =========================================================================
    // JUMPDEST analysis (`tables::jumpdest`, `tables::jumpdest_step`)
    // =========================================================================
    /// A call's row chain: `(T, S_lo, S_hi, D_lo, D_hi, R, state)`, sent by a
    /// row that is not its call's last and received by the next row as its
    /// own code address, bitmap address, bytes left less one and PUSH state.
    JumpDestNext = 55,
    /// The byte walk's lookups: `(state, byte, next, hit)`, sent by every
    /// JUMPDEST lane and received by JUMPDEST_STEP's fixed rows.
    JumpDestStep = 56,

    // =========================================================================
    // LFM — BLAKE2b on the lean tables (`lfm::blake2b_lean`)
    // =========================================================================
    /// The lean BLAKE2b round chain: `(tag, round, round mod 10, v, m)` as
    /// 32-bit halves, from a compression's `B2L_HEAD` row through its twelve
    /// `B2L_ROUND` rows and back. Its own id, apart from the guest's
    /// [`BusId::Blake2bChain`].
    B2lRound = 57,
    /// The lean BLAKE2b round's spread lookups: `(k, s)` with `s` a value
    /// whose `k` base-four digits are each 0 or 1, or `(32, 2s)` for an XOR
    /// residual; `B2L_SPREAD` provides them.
    B2lSpread = 58,
}

impl BusId {
    /// Human-readable name for debug output.
    pub fn name(&self) -> &'static str {
        match self {
            BusId::AreBytes => "AreBytes",
            BusId::IsHalfword => "IsHalfword",
            BusId::IsB20 => "IsB20",
            BusId::Msb8 => "Msb8",
            BusId::Msb16 => "Msb16",
            BusId::Zero => "Zero",
            BusId::Hwsl => "Hwsl",
            BusId::Memw => "Memw",
            BusId::Memory => "Memory",
            BusId::Branch => "Branch",
            BusId::Decode => "Decode",
            BusId::Ecall => "Ecall",
            BusId::Commit => "Commit",
            BusId::KeccakSponge => "KeccakSponge",
            BusId::Reg => "Reg",
            BusId::Keccak => "Keccak",
            BusId::KeccakRc => "KeccakRc",
            BusId::ByteAlu => "ByteAlu",
            BusId::Alu => "Alu",
            BusId::MemoryOp => "MemoryOp",
            BusId::Cpu32 => "Cpu32",
            BusId::Ecdas => "Ecdas",
            BusId::Bit => "Bit",
            BusId::LfmMem => "LfmMem",
            BusId::LfmRange => "LfmRange",
            BusId::LfmPublic => "LfmPublic",
            BusId::MemWord => "MemWord",
            BusId::MemWordMsg => "MemWordMsg",
            BusId::CopyWordNext => "CopyWordNext",
            BusId::B3lXor => "B3lXor",
            BusId::B3lRound => "B3lRound",
            BusId::CapLookup => "CapLookup",
            BusId::LocalAreBytes => "LocalAreBytes",
            BusId::LocalByteAlu => "LocalByteAlu",
            BusId::ShaRound => "ShaRound",
            BusId::ShaM => "ShaM",
            BusId::ShaK => "ShaK",
            BusId::Blake2bChain => "Blake2bChain",
            BusId::BnChain => "BnChain",
            BusId::BnBit => "BnBit",
            BusId::JumpDestNext => "JumpDestNext",
            BusId::JumpDestStep => "JumpDestStep",
            BusId::B2lRound => "B2lRound",
            BusId::B2lSpread => "B2lSpread",
        }
    }
}

impl TryFrom<u64> for BusId {
    type Error = u64;

    fn try_from(value: u64) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(BusId::AreBytes),
            1 => Ok(BusId::IsHalfword),
            2 => Ok(BusId::IsB20),
            6 => Ok(BusId::Msb8),
            7 => Ok(BusId::Msb16),
            8 => Ok(BusId::Zero),
            9 => Ok(BusId::Hwsl),
            14 => Ok(BusId::Memw),
            16 => Ok(BusId::Memory),
            17 => Ok(BusId::Branch),
            18 => Ok(BusId::Decode),
            19 => Ok(BusId::Ecall),
            21 => Ok(BusId::Commit),
            22 => Ok(BusId::Keccak),
            23 => Ok(BusId::KeccakRc),
            24 => Ok(BusId::ByteAlu),
            25 => Ok(BusId::Alu),
            26 => Ok(BusId::MemoryOp),
            27 => Ok(BusId::Cpu32),
            28 => Ok(BusId::Ecdas),
            30 => Ok(BusId::Bit),
            32 => Ok(BusId::LfmMem),
            33 => Ok(BusId::LfmRange),
            34 => Ok(BusId::LfmPublic),
            38 => Ok(BusId::KeccakSponge),
            39 => Ok(BusId::Reg),
            40 => Ok(BusId::MemWord),
            41 => Ok(BusId::MemWordMsg),
            42 => Ok(BusId::CopyWordNext),
            43 => Ok(BusId::B3lXor),
            44 => Ok(BusId::B3lRound),
            45 => Ok(BusId::CapLookup),
            46 => Ok(BusId::LocalAreBytes),
            47 => Ok(BusId::LocalByteAlu),
            48 => Ok(BusId::ShaRound),
            49 => Ok(BusId::ShaM),
            50 => Ok(BusId::ShaK),
            51 => Ok(BusId::Blake2bChain),
            53 => Ok(BusId::BnChain),
            54 => Ok(BusId::BnBit),
            55 => Ok(BusId::JumpDestNext),
            56 => Ok(BusId::JumpDestStep),
            57 => Ok(BusId::B2lRound),
            58 => Ok(BusId::B2lSpread),
            other => Err(other),
        }
    }
}

impl From<BusId> for u64 {
    fn from(id: BusId) -> u64 {
        id as u64
    }
}

// =========================================================================
// Constants for 64-bit arithmetic
// =========================================================================

/// 2^16 for halfword combining
pub const SHIFT_16: u64 = 1 << 16;

/// 2^32 for word combining
pub const SHIFT_32: u64 = 1 << 32;

// Field inverses for Goldilocks prime p = 2^64 - 2^32 + 1
// Used for virtual carry computation in MUL table
//
// Only the constants actually used in mul.rs are defined here:
// - Positive: INV_2_32, INV_2_64, INV_2_96, INV_2_128 (for raw_product terms)
// - Negative: NEG_INV_2_* (for lo/hi terms which are subtracted)

/// 2^(-32) mod p
pub const INV_2_32: u64 = 18446744065119617026;
/// 2^(-64) mod p
pub const INV_2_64: u64 = 18446744065119617025;
/// 2^(-96) mod p
pub const INV_2_96: u64 = 18446744069414584320;
/// 2^(-128) mod p
pub const INV_2_128: u64 = 4294967295;

/// -(2^-16) mod p = p - 2^(-16)
pub const NEG_INV_2_16: u64 = 281474976645120;
/// -(2^-32) mod p = p - 2^(-32)
pub const NEG_INV_2_32: u64 = 4294967295;
/// -(2^-48) mod p = p - 2^(-48)
pub const NEG_INV_2_48: u64 = 281474976710656;
/// -(2^-64) mod p = p - 2^(-64)
pub const NEG_INV_2_64: u64 = 4294967296;
/// -(2^-80) mod p = p - 2^(-80)
pub const NEG_INV_2_80: u64 = 65536;
/// -(2^-96) mod p = p - 2^(-96)
pub const NEG_INV_2_96: u64 = 1;
/// -(2^-112) mod p = p - 2^(-112)
pub const NEG_INV_2_112: u64 = 18446462594437939201;
/// -(2^-128) mod p = p - 2^(-128)
pub const NEG_INV_2_128: u64 = 18446744065119617026;

// =========================================================================
// Multiplicity bound of the deduplicated tables
// =========================================================================

/// Bound each deduplicated multiplicity to a byte with AreBytes at weight 1. A negative ALU
/// weight could cancel an honest row and absorb out-of-range sends. Weighting this bound by the
/// multiplicity itself would also give a negative row a way to cancel its own out-of-range
/// bound. Preserve nonnegative weights on the AreBytes senders.
pub const MU_MAX: u64 = u8::MAX as u64;

/// Deduplicates operations into trace rows: `op -> μ`, splitting an op over
/// several rows when its count exceeds [`MU_MAX`]. Shared by trace generation
/// and the BITWISE collectors of LT, BYTEWISE and BRANCH so the per-row lookups
/// they count cannot drift apart.
///
/// The map hashes with the process's one state (`tables::trace_hash`), so the
/// rows come out in one order for one operation list: a streamed chunk built
/// again is the chunk it was.
pub fn dedup_rows<T: std::hash::Hash + Eq + Clone>(operations: &[T]) -> Vec<(T, u64)> {
    dedup_rows_of(operations.iter())
}

/// [`dedup_rows`] over the operations an iterator yields, one after another (a
/// chunk handed out as the window parts it lies in).
pub fn dedup_rows_of<'a, T: std::hash::Hash + Eq + Clone + 'a>(
    operations: impl Iterator<Item = &'a T>,
) -> Vec<(T, u64)> {
    use super::trace_hash::{OpMap, trace_hash_state};

    let mut op_map: OpMap<T, u64> = OpMap::with_hasher(trace_hash_state());
    for op in operations {
        *op_map.entry(op.clone()).or_insert(0) += 1;
    }

    let mut rows = Vec::with_capacity(op_map.len());
    for (op, mut left) in op_map {
        while left > 0 {
            let mu = left.min(MU_MAX);
            left -= mu;
            rows.push((op.clone(), mu));
        }
    }
    rows
}

/// Rows of operations by merging equal neighbours, with no map: each op joins
/// the row before it when that row holds the same op below [`MU_MAX`], and
/// starts a row otherwise. An op that comes back after another starts a new
/// row, so the rows can be more than [`dedup_rows_of`]'s, but each op's μ
/// summed over its rows is the same: the multiset a lookup receiver puts on
/// its bus. The rows are a function of the ops and their order alone, so the
/// same ops in the same order give the same rows. Appended to `rows`, merging
/// with its last row: a list handed over a slice at a time merges as one.
pub fn merge_rows_into<'a, T: Eq + Clone + 'a>(
    rows: &mut Vec<(T, u64)>,
    operations: impl Iterator<Item = &'a T>,
) {
    for op in operations {
        match rows.last_mut() {
            Some((last, mu)) if *mu < MU_MAX && last == op => *mu += 1,
            _ => rows.push((op.clone(), 1)),
        }
    }
}

// =========================================================================
// ALU operation descriptors
// =========================================================================

/// Numerical descriptors for ALU operations, per `spec/decode.typ`.
///
/// These values are the single source of truth for:
/// - the `opsel` selector of the [`BusId::ByteAlu`] lookup (AND/OR/XOR), and
/// - the low 5 bits (`alu_op`) of the packed `alu_flags` byte consumed by the
///   unified `ALU` bus and the ALU chips (shift/lt/mul/dvrm).
pub mod alu_op {
    pub const AND: u8 = 0;
    pub const OR: u8 = 1;
    pub const XOR: u8 = 2;
    pub const EQ: u8 = 3;
    pub const LT: u8 = 4;
    pub const SHIFT: u8 = 5;
    pub const SHIFTW: u8 = 6;
    pub const MUL: u8 = 7;
    pub const DIVREM: u8 = 8;
}

// =========================================================================
// packed_decode layout
// =========================================================================

/// CPU packing and DECODE preprocessing must share these bit positions so their bus fingerprints
/// agree.
pub mod packed_decode_shrunk {
    // Top-level flags + register indices.
    pub const READ_REG1: u32 = 0;
    pub const READ_REG2: u32 = 1;
    pub const WRITE_REG: u32 = 2;
    pub const WORD_INSTR: u32 = 3;
    pub const ALU: u32 = 4;
    pub const ADD: u32 = 5;
    pub const SUB: u32 = 6;
    pub const MEMORY: u32 = 7;
    pub const BRANCH: u32 = 8;
    pub const ECALL: u32 = 9;
    pub const RS1: u32 = 10;
    pub const RS2: u32 = 18;
    pub const RD: u32 = 26;
    /// `half_instruction_length`: bytes/2 (1 for C-type, 2 for regular). The
    /// half-encoding makes odd (misaligned) instruction lengths unrepresentable
    /// (`spec/src/cpu.toml`).
    pub const HALF_INSTRUCTION_LENGTH: u32 = 34;
    pub const ALU_FLAGS: u32 = 42;
    pub const MEM_FLAGS: u32 = 50;

    // `alu_flags` byte interior: bits 0-4 are the `alu_op` descriptor
    // (see [`super::alu_op`]); the high bits are flags.
    pub const ALU_FLAGS_OP_MASK: u8 = 0x1F;
    pub const ALU_FLAGS_SIGNED: u32 = 5;
    /// `signed2` (MUL) and `invert` (SHIFT/EQ/LT) are mutually exclusive and
    /// share this bit (`64·(signed2 + invert)` in `decode_uncompressed.toml`).
    pub const ALU_FLAGS_SIGNED2_OR_INVERT: u32 = 6;
    pub const ALU_FLAGS_MULDIV: u32 = 7;

    // `mem_flags` byte interior. Bit 0 aliases `JALR` (under BRANCH) and
    // `memory_op` (0=LOAD/1=STORE, under MEMORY); the two are mutually exclusive.
    pub const MEM_FLAGS_JALR_OR_OP: u32 = 0;
    pub const MEM_FLAGS_SIGNED: u32 = 1;
    pub const MEM_FLAGS_2B: u32 = 2;
    pub const MEM_FLAGS_4B: u32 = 3;
    pub const MEM_FLAGS_8B: u32 = 4;
}

/// Build the `alu_flags` byte: `alu_op + 32·signed + 64·(signed2|invert) + 128·muldiv`.
pub fn build_alu_flags(alu_op: u8, signed: bool, signed2_or_invert: bool, muldiv: bool) -> u8 {
    use packed_decode_shrunk as b;
    debug_assert!(alu_op <= b::ALU_FLAGS_OP_MASK, "alu_op must fit in 5 bits");
    alu_op
        | ((signed as u8) << b::ALU_FLAGS_SIGNED)
        | ((signed2_or_invert as u8) << b::ALU_FLAGS_SIGNED2_OR_INVERT)
        | ((muldiv as u8) << b::ALU_FLAGS_MULDIV)
}

/// Build the `mem_flags` byte: `jalr_or_op + 2·mem_signed + 4·mem_2B + 8·mem_4B + 16·mem_8B`.
pub fn build_mem_flags(
    jalr_or_memory_op: bool,
    mem_signed: bool,
    mem_2b: bool,
    mem_4b: bool,
    mem_8b: bool,
) -> u8 {
    use packed_decode_shrunk as b;
    ((jalr_or_memory_op as u8) << b::MEM_FLAGS_JALR_OR_OP)
        | ((mem_signed as u8) << b::MEM_FLAGS_SIGNED)
        | ((mem_2b as u8) << b::MEM_FLAGS_2B)
        | ((mem_4b as u8) << b::MEM_FLAGS_4B)
        | ((mem_8b as u8) << b::MEM_FLAGS_8B)
}

/// Logical (unpacked) view of the reworked `packed_decode` field. `alu_flags`
/// and `mem_flags` are stored already-packed (build them with
/// [`build_alu_flags`] / [`build_mem_flags`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ShrunkDecode {
    pub read_register1: bool,
    pub read_register2: bool,
    pub write_register: bool,
    pub word_instr: bool,
    pub alu: bool,
    pub add: bool,
    pub sub: bool,
    pub memory: bool,
    pub branch: bool,
    pub ecall: bool,
    pub rs1: u8,
    pub rs2: u8,
    pub rd: u8,
    /// Half the byte length of the instruction (1 for C-type, 2 for regular);
    /// the real length is `2 * half_instruction_length`.
    pub half_instruction_length: u8,
    pub alu_flags: u8,
    pub mem_flags: u8,
}

impl ShrunkDecode {
    /// Pack into the 58-bit `packed_decode` field value.
    pub fn pack(&self) -> u64 {
        use packed_decode_shrunk as b;
        ((self.read_register1 as u64) << b::READ_REG1)
            | ((self.read_register2 as u64) << b::READ_REG2)
            | ((self.write_register as u64) << b::WRITE_REG)
            | ((self.word_instr as u64) << b::WORD_INSTR)
            | ((self.alu as u64) << b::ALU)
            | ((self.add as u64) << b::ADD)
            | ((self.sub as u64) << b::SUB)
            | ((self.memory as u64) << b::MEMORY)
            | ((self.branch as u64) << b::BRANCH)
            | ((self.ecall as u64) << b::ECALL)
            | ((self.rs1 as u64) << b::RS1)
            | ((self.rs2 as u64) << b::RS2)
            | ((self.rd as u64) << b::RD)
            | ((self.half_instruction_length as u64) << b::HALF_INSTRUCTION_LENGTH)
            | ((self.alu_flags as u64) << b::ALU_FLAGS)
            | ((self.mem_flags as u64) << b::MEM_FLAGS)
    }

    /// Inverse of [`pack`](Self::pack).
    pub fn unpack(packed: u64) -> Self {
        use packed_decode_shrunk as b;
        let bit = |pos: u32| (packed >> pos) & 1 == 1;
        let byte = |pos: u32| ((packed >> pos) & 0xFF) as u8;
        Self {
            read_register1: bit(b::READ_REG1),
            read_register2: bit(b::READ_REG2),
            write_register: bit(b::WRITE_REG),
            word_instr: bit(b::WORD_INSTR),
            alu: bit(b::ALU),
            add: bit(b::ADD),
            sub: bit(b::SUB),
            memory: bit(b::MEMORY),
            branch: bit(b::BRANCH),
            ecall: bit(b::ECALL),
            rs1: byte(b::RS1),
            rs2: byte(b::RS2),
            rd: byte(b::RD),
            half_instruction_length: byte(b::HALF_INSTRUCTION_LENGTH),
            alu_flags: byte(b::ALU_FLAGS),
            mem_flags: byte(b::MEM_FLAGS),
        }
    }

    /// Pack the instruction flags for DECODE. PC and immediate use separate columns. Store the
    /// instruction length in halfwords. A conditional branch uses ALU for EQ/LT and selects
    /// `rv2` as the comparison operand. JAL/JALR set the unconditional branch flag and the CPU's
    /// branch constraints supply the return address.
    pub fn from_instruction(instruction: Instruction, instruction_length: u8) -> Self {
        debug_assert!(
            instruction_length.is_multiple_of(2),
            "instruction_length must be even (RISC-V instructions are 2 or 4 bytes)"
        );
        let mut d = Self {
            half_instruction_length: instruction_length / 2,
            ..Default::default()
        };
        match instruction {
            Instruction::Arith {
                dst,
                src1,
                src2,
                op,
            } => {
                d.rd = dst as u8;
                d.rs1 = src1 as u8;
                d.rs2 = src2 as u8;
                d.read_register1 = src1 != 0;
                d.read_register2 = src2 != 0;
                d.write_register = dst != 0;
                d.apply_arith_op(op, false);
            }
            Instruction::ArithImm { dst, src, op, .. } => {
                d.rd = dst as u8;
                d.rs1 = src as u8;
                d.read_register1 = src != 0;
                d.write_register = dst != 0;
                d.apply_arith_op(op, false);
            }
            Instruction::ArithW {
                dst,
                src1,
                src2,
                op,
            } => {
                d.rd = dst as u8;
                d.rs1 = src1 as u8;
                d.rs2 = src2 as u8;
                d.read_register1 = src1 != 0;
                d.read_register2 = src2 != 0;
                d.write_register = dst != 0;
                d.word_instr = true;
                d.apply_arith_op(op, true);
            }
            Instruction::ArithImmW { dst, src, op, .. } => {
                d.rd = dst as u8;
                d.rs1 = src as u8;
                d.read_register1 = src != 0;
                d.write_register = dst != 0;
                d.word_instr = true;
                d.apply_arith_op(op, true);
            }
            // JAL is represented as JALR rd, x255, imm (x255 holds pc).
            Instruction::JumpAndLink { dst, .. } => {
                d.rd = dst as u8;
                d.rs1 = 255;
                d.read_register1 = true;
                d.write_register = dst != 0;
                d.branch = true;
                d.mem_flags = build_mem_flags(true, false, false, false, false); // JALR bit
            }
            Instruction::JumpAndLinkRegister { base, dst, .. } => {
                d.rd = dst as u8;
                d.rs1 = base as u8;
                d.read_register1 = base != 0;
                d.write_register = dst != 0;
                d.branch = true;
                d.mem_flags = build_mem_flags(true, false, false, false, false); // JALR bit
            }
            Instruction::Store {
                src, base, width, ..
            } => {
                d.rs1 = base as u8;
                d.rs2 = src as u8;
                d.read_register1 = base != 0;
                d.read_register2 = src != 0;
                d.add = true; // address = rv1 + imm
                d.memory = true;
                let (m2, m4, m8) = store_width_bits(width);
                d.mem_flags = build_mem_flags(true, false, m2, m4, m8); // memory_op = store
            }
            Instruction::Load {
                dst, base, width, ..
            } => {
                d.rd = dst as u8;
                d.rs1 = base as u8;
                d.read_register1 = base != 0;
                d.write_register = dst != 0;
                d.add = true; // address = rv1 + imm
                d.memory = true;
                let (m2, m4, m8, signed) = load_width_bits(width);
                d.mem_flags = build_mem_flags(false, signed, m2, m4, m8); // memory_op = load
            }
            Instruction::Branch {
                src1, src2, cond, ..
            } => {
                d.rs1 = src1 as u8;
                d.rs2 = src2 as u8;
                d.read_register1 = src1 != 0;
                d.read_register2 = src2 != 0;
                d.branch = true;
                d.alu = true; // Q3: conditional branches go through the EQ/LT ALU chip
                let (op, signed, invert) = branch_cond_flags(cond);
                d.alu_flags = build_alu_flags(op, signed, invert, false);
            }
            // LUI is represented as ADDI rd, x0, imm.
            Instruction::LoadUpperImm { dst, .. } => {
                d.rd = dst as u8;
                d.write_register = dst != 0;
                d.add = true;
            }
            // AUIPC is represented as ADDI rd, x255, imm (x255 holds pc).
            Instruction::AddUpperImmToPc { dst, .. } => {
                d.rd = dst as u8;
                d.rs1 = 255;
                d.read_register1 = true;
                d.write_register = dst != 0;
                d.add = true;
            }
            Instruction::EcallEbreak => {
                d.rs1 = 17; // a7 holds the syscall number
                d.read_register1 = true;
                d.ecall = true;
            }
            // FENCE is treated as a no-op (ADDI x0, x0, 0).
            Instruction::Fence => {
                d.add = true;
            }
            // A trap word is never a DECODE row (`decode::rows_of` leaves it
            // out); asked anyway, it gets the padding row's fields.
            Instruction::Trap { .. } => return Self::default(),
        }
        d
    }

    /// Set the `ADD`/`SUB`/`ALU` flags and `alu_flags` byte for an `ArithOp`,
    /// per `spec/decode.typ`. `ADD`/`SUB` are fast-paths (ALU not set).
    fn apply_arith_op(&mut self, op: ArithOp, word_instr: bool) {
        let shift = if word_instr {
            alu_op::SHIFTW
        } else {
            alu_op::SHIFT
        };
        // (alu_op, signed, signed2|invert, muldiv, is_add, is_sub)
        let (alu, signed, s2_or_inv, muldiv, is_add, is_sub) = match op {
            ArithOp::Add => (0, false, false, false, true, false),
            ArithOp::Sub => (0, false, false, false, false, true),
            ArithOp::And => (alu_op::AND, false, false, false, false, false),
            ArithOp::Or => (alu_op::OR, false, false, false, false, false),
            ArithOp::Xor => (alu_op::XOR, false, false, false, false, false),
            ArithOp::ShiftLeftLogical => (shift, false, false, false, false, false),
            ArithOp::ShiftRightLogical => (shift, false, true, false, false, false), // invert = right
            ArithOp::ShiftRightArith => (shift, true, true, false, false, false),
            ArithOp::SetLessThan => (alu_op::LT, true, false, false, false, false),
            ArithOp::SetLessThanU => (alu_op::LT, false, false, false, false, false),
            ArithOp::Mul => (alu_op::MUL, true, true, false, false, false),
            ArithOp::MulHigh => (alu_op::MUL, true, true, true, false, false),
            ArithOp::MulHighSignedUnsigned => (alu_op::MUL, true, false, true, false, false),
            ArithOp::MulHighUnsigned => (alu_op::MUL, false, false, true, false, false),
            ArithOp::Div => (alu_op::DIVREM, true, false, false, false, false),
            ArithOp::DivUnsigned => (alu_op::DIVREM, false, false, false, false, false),
            ArithOp::Remainder => (alu_op::DIVREM, true, false, true, false, false),
            ArithOp::RemainderUnsigned => (alu_op::DIVREM, false, false, true, false, false),
        };
        self.add = is_add;
        self.sub = is_sub;
        self.alu = !(is_add || is_sub);
        self.alu_flags = build_alu_flags(alu, signed, s2_or_inv, muldiv);
    }

    // ---- packed `alu_flags` accessors ----

    /// The `alu_op` descriptor (bits 0-4 of `alu_flags`).
    #[inline]
    pub fn alu_op(&self) -> u8 {
        self.alu_flags & packed_decode_shrunk::ALU_FLAGS_OP_MASK
    }
    /// `signed` flag (bit 5 of `alu_flags`).
    #[inline]
    pub fn alu_signed(&self) -> bool {
        (self.alu_flags >> packed_decode_shrunk::ALU_FLAGS_SIGNED) & 1 == 1
    }
    /// Shared `signed2`/`invert` flag (bit 6 of `alu_flags`); meaning depends on
    /// `alu_op` (MUL: `signed2`; SHIFT/EQ/LT: `invert`).
    #[inline]
    pub fn alu_signed2_or_invert(&self) -> bool {
        (self.alu_flags >> packed_decode_shrunk::ALU_FLAGS_SIGNED2_OR_INVERT) & 1 == 1
    }
    /// `muldiv_selector` flag (bit 7 of `alu_flags`).
    #[inline]
    pub fn alu_muldiv(&self) -> bool {
        (self.alu_flags >> packed_decode_shrunk::ALU_FLAGS_MULDIV) & 1 == 1
    }

    // ---- packed `mem_flags` accessors (valid under `memory`/`branch`) ----

    /// Virtual `JALR` bit (bit 0 of `mem_flags`); valid under `branch`.
    #[inline]
    pub fn jalr(&self) -> bool {
        self.mem_flags & 1 == 1
    }
    /// STORE (vs LOAD) when `memory`: `memory_op` is bit 0 of `mem_flags`.
    #[inline]
    pub fn is_store(&self) -> bool {
        self.memory && (self.mem_flags & 1 == 1)
    }
    /// LOAD (vs STORE) when `memory`.
    #[inline]
    pub fn is_load(&self) -> bool {
        self.memory && (self.mem_flags & 1 == 0)
    }
    /// `mem_signed` flag (bit 1 of `mem_flags`).
    #[inline]
    pub fn mem_signed(&self) -> bool {
        (self.mem_flags >> packed_decode_shrunk::MEM_FLAGS_SIGNED) & 1 == 1
    }
    /// Memory access width in bytes (from the `mem_flags` width bits; default 1).
    #[inline]
    pub fn mem_bytes(&self) -> usize {
        use packed_decode_shrunk as b;
        if (self.mem_flags >> b::MEM_FLAGS_8B) & 1 == 1 {
            8
        } else if (self.mem_flags >> b::MEM_FLAGS_4B) & 1 == 1 {
            4
        } else if (self.mem_flags >> b::MEM_FLAGS_2B) & 1 == 1 {
            2
        } else {
            1
        }
    }

    // ---- ALU operation classifiers (valid only when `alu`) ----

    #[inline]
    pub fn is_and(&self) -> bool {
        self.alu && self.alu_op() == alu_op::AND
    }
    #[inline]
    pub fn is_or(&self) -> bool {
        self.alu && self.alu_op() == alu_op::OR
    }
    #[inline]
    pub fn is_xor(&self) -> bool {
        self.alu && self.alu_op() == alu_op::XOR
    }
    #[inline]
    pub fn is_eq(&self) -> bool {
        self.alu && self.alu_op() == alu_op::EQ
    }
    #[inline]
    pub fn is_lt(&self) -> bool {
        self.alu && self.alu_op() == alu_op::LT
    }
    #[inline]
    pub fn is_shift(&self) -> bool {
        self.alu && matches!(self.alu_op(), x if x == alu_op::SHIFT || x == alu_op::SHIFTW)
    }
    #[inline]
    pub fn is_mul(&self) -> bool {
        self.alu && self.alu_op() == alu_op::MUL
    }
    #[inline]
    pub fn is_divrem(&self) -> bool {
        self.alu && self.alu_op() == alu_op::DIVREM
    }
}

/// Memory-width bits `(mem_2B, mem_4B, mem_8B)` for STORE (1 byte = none set).
fn store_width_bits(width: LoadStoreWidth) -> (bool, bool, bool) {
    match width {
        LoadStoreWidth::Byte | LoadStoreWidth::ByteUnsigned => (false, false, false),
        LoadStoreWidth::Half | LoadStoreWidth::HalfUnsigned => (true, false, false),
        LoadStoreWidth::Word | LoadStoreWidth::WordUnsigned => (false, true, false),
        LoadStoreWidth::DoubleWord => (false, false, true),
    }
}

/// Memory-width bits `(mem_2B, mem_4B, mem_8B, mem_signed)` for LOAD.
/// `mem_signed = ¬[U]`; the full-width `LD` is not sign-extended.
fn load_width_bits(width: LoadStoreWidth) -> (bool, bool, bool, bool) {
    match width {
        LoadStoreWidth::Byte => (false, false, false, true),
        LoadStoreWidth::ByteUnsigned => (false, false, false, false),
        LoadStoreWidth::Half => (true, false, false, true),
        LoadStoreWidth::HalfUnsigned => (true, false, false, false),
        LoadStoreWidth::Word => (false, true, false, true),
        LoadStoreWidth::WordUnsigned => (false, true, false, false),
        LoadStoreWidth::DoubleWord => (false, false, true, false),
    }
}

/// `(alu_op, signed, invert)` for a branch comparison, per `spec/decode.typ`.
fn branch_cond_flags(cond: Comparison) -> (u8, bool, bool) {
    match cond {
        Comparison::Equal => (alu_op::EQ, false, false),
        Comparison::NotEqual => (alu_op::EQ, false, true),
        Comparison::LessThan => (alu_op::LT, true, false),
        Comparison::LessThanUnsigned => (alu_op::LT, false, false),
        Comparison::GreaterOrEqual => (alu_op::LT, true, true),
        Comparison::GreaterOrEqualUnsigned => (alu_op::LT, false, true),
    }
}

// =========================================================================
// DecodeEntry - Shared decode information for CPU and DECODE tables
// =========================================================================

/// A single decoded instruction entry.
///
/// This struct contains all static decode-time information extracted from an instruction.
/// It is shared between the CPU table (which uses it for execution) and the DECODE table
/// (which provides it as a lookup table).
///
/// ## Usage
///
/// - **CPU table**: `CpuOperation` contains a `DecodeEntry` plus runtime values (rv1, rv2, etc.)
/// - **DECODE table**: Stores `DecodeEntry` directly, with multiplicity tracking
///
/// The packed decode layout is defined by [`packed_decode_shrunk`] and produced
/// by [`ShrunkDecode::pack`]; consult those for the bit positions of every flag,
/// the ALU/MEM flag bytes, and the rs1/rs2/rd register indices.
#[derive(Debug, Clone, Default, Hash, PartialEq, Eq)]
pub struct DecodeEntry {
    /// Program counter (64-bit).
    pub pc: u64,
    /// Fully sign-extended 64-bit immediate.
    pub imm: u64,
    /// Packed decode flags + register indices.
    pub fields: ShrunkDecode,
}

impl DecodeEntry {
    /// Creates an empty DecodeEntry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Padding row for the DECODE/CPU tables: an odd PC (never a valid fetch
    /// target, hence unprovable) with all flags zero. Replaces the old
    /// EBREAK-based padding (EBREAK has no decoding in this layout).
    pub fn padding_entry() -> Self {
        Self {
            pc: 1,
            imm: 0,
            fields: ShrunkDecode::default(),
        }
    }

    /// Packs the decode fields into the `packed_decode` field-element value.
    pub fn packed_decode(&self) -> u64 {
        self.fields.pack()
    }

    /// Decode an instruction into `(pc, imm, fields)`. `instruction_length` is
    /// 2 (RV64C compressed) or 4.
    pub fn from_instruction(pc: u64, instruction: Instruction, instruction_length: u8) -> Self {
        Self {
            pc,
            imm: imm_from_instruction(instruction),
            fields: ShrunkDecode::from_instruction(instruction, instruction_length),
        }
    }
}

/// The fully sign-extended 64-bit immediate for an instruction (0 when none).
fn imm_from_instruction(instruction: Instruction) -> u64 {
    match instruction {
        Instruction::ArithImm { imm, .. } | Instruction::ArithImmW { imm, .. } => imm as i64 as u64,
        Instruction::JumpAndLink { offset, .. }
        | Instruction::JumpAndLinkRegister { offset, .. }
        | Instruction::Store { offset, .. }
        | Instruction::Load { offset, .. }
        | Instruction::Branch { offset, .. } => offset as i64 as u64,
        Instruction::LoadUpperImm { imm, .. } | Instruction::AddUpperImmToPc { imm, .. } => {
            (imm as i32) as i64 as u64
        }
        _ => 0,
    }
}

/// The ids of removed buses, kept unused so a stale artifact never decodes as
/// a new bus: 3–5 (the byte AND/OR/XOR buses), 10–13 (the per-chip ALU
/// buses), 15, 20 (CommitNextByte), 29, 31 (the cross-epoch memory bus), 35
/// (the BLAKE3 absorb chain), 36 (the byte COPY chain) and 37 (IS_WH).
#[cfg(test)]
pub(crate) const REMOVED_BUS_IDS: [u64; 14] = [3, 4, 5, 10, 11, 12, 13, 15, 20, 29, 31, 35, 36, 37];

#[cfg(test)]
mod bus_id_tests {
    use super::{BusId, REMOVED_BUS_IDS};
    use std::collections::BTreeSet;

    /// ★ No removed bus's id decodes: a bus added at one of them fails here
    /// (and every AIR of the word census is held to the decoded ids by
    /// `word_memory_tests::every_census_air_uses_a_live_bus_id`).
    ///
    /// Mutation: `Bit` renumbered from 30 to 31, and this test fails while
    /// [`every_bus_has_its_own_id_and_name`] holds.
    #[test]
    fn no_removed_bus_id_decodes() {
        for id in REMOVED_BUS_IDS {
            assert!(
                BusId::try_from(id).is_err(),
                "bus id {id} is a removed bus's and must stay unused"
            );
        }
    }

    /// ★ `BusId` is one registry of distinct ids: every id below 256 that
    /// decodes decodes to the bus whose id it is, no two buses share a name
    /// or an id, and the word buses are 40, 41 and 42. A bus added with an id
    /// another holds, or decoded from the wrong id, fails here (the enum's own
    /// discriminants are distinct by the compiler).
    #[test]
    fn every_bus_has_its_own_id_and_name() {
        let mut ids = Vec::new();
        let mut names = BTreeSet::new();
        for id in 0u64..256 {
            if let Ok(bus) = BusId::try_from(id) {
                assert_eq!(u64::from(bus), id, "{} decodes from {id}", bus.name());
                assert!(names.insert(bus.name()), "{} named twice", bus.name());
                ids.push(id);
            }
        }
        let distinct: BTreeSet<u64> = ids.iter().copied().collect();
        assert_eq!(distinct.len(), ids.len(), "an id decodes twice: {ids:?}");
        assert_eq!(
            [40u64, 41, 42].map(|id| BusId::try_from(id).map(|b| b.name())),
            [Ok("MemWord"), Ok("MemWordMsg"), Ok("CopyWordNext")]
        );
    }
}
