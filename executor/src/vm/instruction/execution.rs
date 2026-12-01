use crate::vm::{
    instruction::decoding::{ArithOp, Comparison, Instruction, LoadStoreWidth},
    logs::Log,
    memory::{GuestMemory, MemoryError},
    registers::Registers,
};

const REGULAR_PC_UPDATE: u64 = 4;

/// Declares `SyscallNumbers` and derives `ALL` from the same variant list, so a
/// syscall added to the enum is enumerated by everything driven off `ALL` (the
/// CLI's accelerator-parity test) without a second list to keep in sync.
macro_rules! syscall_numbers {
    ($($(#[$meta:meta])* $variant:ident = $discriminant:literal,)+) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum SyscallNumbers {
            $($(#[$meta])* $variant = $discriminant,)+
        }

        impl SyscallNumbers {
            /// Every variant, generated alongside the enum.
            pub const ALL: &'static [SyscallNumbers] = &[$(SyscallNumbers::$variant,)+];
        }
    };
}

syscall_numbers! {
    /// Placeholder discriminant. The actual syscall value is `KECCAK_SYSCALL_NUMBER`.
    KeccakPermute = 0,
    Print = 1,
    Panic = 2,
    // Placeholder discriminant. The actual syscall value is BLAKE3_SYSCALL_NUMBER.
    Blake3Compress = 3,
    // Placeholder discriminant. The actual syscall value is
    // BLAKE3_ABSORB_SYSCALL_NUMBER.
    Blake3Absorb = 4,
    Commit = 64,
    Halt = 93,
    /// Placeholder discriminant. The actual syscall value is `ECSM_SYSCALL_NUMBER`.
    Ecsm = 94,
    /// Placeholder discriminant. The actual syscall value is
    /// `HINT_SYSCALL_NUMBER`. Non-constraining hint (host computes modular
    /// inverse/sqrt, guest verifies).
    Hint = 95,
    /// Placeholder discriminant. The actual syscall value is
    /// `DMA_MEMCPY_SYSCALL_NUMBER`. `memcpy` and `memmove` chunks are proven by
    /// the COPY table.
    DmaMemcpy = 96,
    /// Placeholder discriminant. The actual syscall value is
    /// `DMA_MEMSET_SYSCALL_NUMBER`. `memset` chunks are proven by the same
    /// COPY table, which derives the inverted timestamp order from this number.
    DmaMemset = 97,
    /// Placeholder discriminant. The actual syscall value is
    /// `KECCAK256_SYSCALL_NUMBER`: Keccak-256 of a guest buffer, proven by the
    /// KECCAK table's sponge mode.
    Keccak256 = 98,
    /// Placeholder discriminant. The actual syscall value is `ECREC_SYSCALL_NUMBER`.
    Ecrec = 99,
    /// Placeholder discriminant. The actual syscall value is
    /// `SHA256_SYSCALL_NUMBER`: one SHA-256 compression, proven by the SHA256
    /// table and its round, schedule and constant tables.
    Sha256 = 100,
    /// Placeholder discriminant. The actual syscall value is
    /// `ARITH256_SYSCALL_NUMBER`: one 256-bit modular multiply, add or subtract,
    /// proven by the ARITH256 table (`crate::arith`).
    Arith256 = 101,
    /// Placeholder discriminant. The actual syscall value is
    /// `ARITH256_WIDE_SYSCALL_NUMBER`: a 256-bit multiply-add split at `2^256`,
    /// proven by the ARITH256_WIDE table.
    Arith256Wide = 102,
    /// Placeholder discriminant. The actual syscall value is
    /// `ARITH256_DIV_SYSCALL_NUMBER`: a 512-by-256-bit division, proven by the
    /// ARITH256_DIV table.
    Arith256Div = 103,
    /// Placeholder discriminant. The actual syscall value is
    /// `FP381_SYSCALL_NUMBER`: one multiply, add, subtract or invert in BLS12-381's
    /// base field, proven by the FP381 table (`crate::fp381`).
    Fp381 = 107,
    /// Placeholder discriminant. The actual syscall value is
    /// `FP2_381_SYSCALL_NUMBER`: the same in the field's quadratic extension,
    /// proven by the FP2_381 table.
    Fp2Bls381 = 108,
    /// Placeholder for the FP254 call in BN254's base field.
    Fp254 = 109,
    /// Placeholder for the FP2_254 call in BN254's quadratic extension.
    Fp2Bn254 = 110,
}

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

pub use crate::fp381::{
    FP2_254_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER, FP254_SYSCALL_NUMBER, FP381_SYSCALL_NUMBER,
};

/// Syscall number for KeccakPermute (u64::MAX - 1 = 0xFFFF_FFFF_FFFF_FFFE).
///
/// Cannot be an enum discriminant because it exceeds isize::MAX.
pub const KECCAK_SYSCALL_NUMBER: u64 = u64::MAX - 1;
const KECCAK_STATE_BYTES: u64 = 25 * 8;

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

/// Syscall number for the BLAKE3 6-round compression accelerator
/// (u64::MAX - 2 = 0xFFFF_FFFF_FFFF_FFFD).
///
/// This is the **6-round internal variant** of the BLAKE3 compression function
/// (`thoughts/blake3/blake3-chip/DESIGN.md`), intended for in-house Merkle /
/// Fiat–Shamir use — it is NOT standard 7-round BLAKE3 and its security rests
/// on the named 6-round assumption recorded in the design.
///
/// ABI: `x10` = 8-byte-aligned pointer to a 176-byte state region laid out as
/// consecutive little-endian dwords at `addr + 8k`:
///
/// | dword k | contents                                   |
/// |---------|--------------------------------------------|
/// | 0..=3   | `h[0..8]` chaining value (2 u32 words/dword) |
/// | 4..=11  | `m[0..16]` message block                     |
/// | 12      | `t` counter (`t_lo = low u32 → v[12]`, `t_hi = high u32 → v[13]`) |
/// | 13      | `block_len` (low u32) \| `flags` (high u32)  |
/// | 14..=21 | `out[0..16]` — written by the syscall        |
pub const BLAKE3_SYSCALL_NUMBER: u64 = u64::MAX - 2;
/// Bytes of the BLAKE3 state region: 112 input + 64 output.
const BLAKE3_STATE_BYTES: u64 = 22 * 8;
/// Dword offset of `out[0..16]` inside the BLAKE3 state region.
const BLAKE3_OUT_DWORDS: u64 = 14;

/// Syscall number for the BLAKE3 6-round **chained absorb** accelerator
/// (u64::MAX - 3 = 0xFFFF_FFFF_FFFF_FFFC).
///
/// Same 6-round internal compression as [`BLAKE3_SYSCALL_NUMBER`], but one ecall
/// folds a run of `num_blocks` consecutive 64-byte message blocks into the
/// chaining value instead of one. That is the whole point: a guest hashing a
/// 1 KiB message pays one ecall and one marshaling round-trip rather than
/// sixteen, and the prover receives one `Ecall` bus tuple per absorb rather than
/// one per compression.
///
/// ABI:
///
/// | register | contents |
/// |----------|----------|
/// | `x10` | 8-byte-aligned pointer to the 64-byte control region |
/// | `x11` | 8-byte-aligned pointer to `num_blocks * 64` message bytes |
/// | `x12` | `num_blocks`, in `1..=`[`BLAKE3_ABSORB_MAX_BLOCKS`] |
/// | `x13` | `first_flags`, the flag word of the run's FIRST block (`< 2^32`) |
///
/// Control region, as consecutive little-endian dwords at `ctrl + 8k`:
///
/// | dword k | contents |
/// |---------|----------|
/// | 0..=3   | `cv_in[0..8]` — the incoming chaining value (read) |
/// | 4..=7   | `cv_out[0..8]` — the outgoing chaining value (written) |
///
/// `cv_in` and `cv_out` are disjoint on purpose: every memory access of one
/// absorb happens at a single timestamp, and the chip reads `cv_in` and writes
/// `cv_out` through SEPARATE `Memw` interactions (one gated on the group's first
/// row, one on its last). Two separate interactions at one timestamp on one
/// address are a pair the MEMW consistency argument cannot order, so the two
/// halves have to be disjoint — and for the same reason the control and message
/// regions must not overlap ([`ExecutionError::Blake3AbsorbRegionOverlap`]).
///
/// Note this is a consequence of the chip's interaction layout, NOT a blanket
/// property of the machine: a single COMBINED read+write interaction on one
/// address at one timestamp is fine, and is exactly what keccak does for its 25
/// lanes and what the single-compression BLAKE3 mode does for its output region
/// (the `old_out` columns). Stated broadly the rule would imply keccak is
/// broken, which it is not.
///
/// The block schedule this applies — `t = 0`, `block_len = 64` on every block,
/// `first_flags` on block 0 and `0` on every later block — is a SECOND statement
/// of the flag framing that `crypto`'s `Blake3Chain` owns (this crate cannot
/// call it: `executor` does not depend on `crypto/crypto`). It is therefore
/// parity-gated against `Blake3Chain` over exhaustive message lengths rather
/// than trusted; see [`blake3_absorb_chain_6round`].
pub const BLAKE3_ABSORB_SYSCALL_NUMBER: u64 = u64::MAX - 3;
/// Bytes of one BLAKE3 message block.
pub const BLAKE3_BLOCK_BYTES: u64 = 64;
/// Dwords in the absorb control region: 4 for `cv_in`, 4 for `cv_out`.
pub const BLAKE3_ABSORB_CTRL_DWORDS: u64 = 8;
/// Dword offset of `cv_out` inside the absorb control region.
pub const BLAKE3_ABSORB_CV_OUT_DWORD: u64 = 4;
/// Largest `num_blocks` one absorb ecall accepts — 1 024 blocks, 64 KiB of
/// message.
///
/// A guest with more to hash calls again; the chain is stateless across calls
/// because the chaining value travels through the control region.
///
/// Three things the cap has to do, in increasing order of how easy they are to
/// get wrong:
///
/// 1. **Soundness.** The chip counts a group's rows down from `num_blocks` in a
///    single field element, so the count must stay far below the modulus for
///    "the group has exactly `num_blocks` rows" to follow from "the counter
///    reaches 1".
/// 2. **Address arithmetic.** `num_blocks * 64` must not wrap.
/// 3. ★ **Trace height.** Every other accelerator is one CPU cycle to one chip
///    row, so an epoch's table heights are implicitly bounded by its cycle
///    budget — epochs split on cycles. This ecall is the first to break that
///    ratio: it is ONE cycle and up to `BLAKE3_ABSORB_MAX_BLOCKS` BLAKE3 rows,
///    and the BLAKE3 table has no entry in `prover::tables::max_rows` at all.
///    At 3 219 columns a row is ~26 KiB of trace, so an unbounded absorb near
///    an epoch boundary could demand a table height nothing sized for.
///
/// 1 024 is chosen for (3), and it is free: the guest cost of an absorb is flat
/// in message length past ~4 blocks (measured 552 cycles at both 256 B and
/// 1 KiB, 558 at 4 KiB), and real absorbs — verifier leaves, transcript
/// segments — are KiB-class. So capping at 64 KiB costs nothing measurable and
/// bounds one ecall's trace to ~26 MiB instead of ~1.7 GiB.
pub const BLAKE3_ABSORB_MAX_BLOCKS: u64 = 1 << 10;

/// Syscall number for the ECSM (elliptic-curve scalar multiply) accelerator.
///
/// The spec uses ECALL number `-11`; interpreted as an unsigned 64-bit value that is
/// `u64::MAX - 10 = 0xFFFF_FFFF_FFFF_FFF5`, which the ECSM core table puts on the `Ecall`
/// bus as `[lo32, hi32] = [2^32 - 11, 2^32 - 1]`.
pub const ECSM_SYSCALL_NUMBER: u64 = u64::MAX - 10;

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

/// Syscall number for the copy accelerator, serving `memcpy` and `memmove`.
///
/// The spec uses ECALL number `-30`, i.e. `u64::MAX - 29 = 0xFFFF_FFFF_FFFF_FFE2`,
/// which the COPY table puts on the `Ecall` bus as
/// `[lo32, hi32] = [2^32 - 30, 2^32 - 1]`.
///
/// It starts a new group deliberately. `-1` through `-10` are reserved for hash
/// accelerators (`-1` SHA256, `-2` KECCAK today), and the earlier `-3`/`-4` pair sat
/// inside that range. Must match `syscalls/src/syscalls.rs`.
pub const DMA_MEMCPY_SYSCALL_NUMBER: u64 = u64::MAX - 29;
/// Maximum bytes accepted by one DMA ecall. The guest `memcpy` stub chunks larger
/// copies to stay under it, and it sizes the fixed scratch buffer the snapshot below
/// copies through. The AIR does *not* enforce it — the spec places no bound on
/// `count` — so the executor is strictly stricter than the chip here, and this limit
/// is the side to relax if the two are ever made to agree.
pub const DMA_MEMCPY_MAX_BYTES: u64 = 256;

/// Width of one COPY row: eight bytes while at least eight remain, then one per
/// remaining byte.
///
/// The AIR does not require this schedule. `single` is a free bit, so a one-byte row
/// is legal at any count and a prover may walk one-byte rows to reach eight-byte
/// alignment and keep the body on the cheaper `MEMW_A` table. This function simply
/// declines to.
///
/// It used to do exactly that, splitting whenever `src` and `dst` shared a residue
/// mod 8. Measured on a real mainnet block, that cost more than it saved: prove time
/// 109.169s without the split against 111.780s with it, with row counts lower and
/// committed elements unchanged on three of four fixtures and lower on the fourth.
/// The reason is that the chip has only two widths. Aligning an end costs up to seven
/// one-byte rows at the head and shifts the tail into up to seven more, so buying two
/// or three `MEMW_A` rows costs a dozen rows on the wider `MEMW` table. A schedule
/// gated on a minimum body length could still win; the AIR already permits it, so it
/// can be added later without touching the constraint system or the proof format.
///
/// `src`, `dst`, `offset` and `is_write` stay in the signature for that reason: every
/// consumer — the executor's row count, the trace builder, the sizing pass and the CLI
/// report — already routes through here, so a future schedule needs no new plumbing.
pub fn copy_row_width(src: u64, dst: u64, offset: u64, remaining: u64, is_write: bool) -> u8 {
    if remaining < 8 {
        return 1;
    }
    let _ = (src, dst, offset, is_write);
    8
}

/// Total COPY rows one ecall produces.
///
/// There is no separate terminal row: the chain ends on the row that moves the last
/// bytes, which is the row where `count == step`. A zero-length call still needs one
/// row, the degenerate `(count, first) = (0, 1)` state the AIR admits.
///
/// The width follows from `count` alone today, so this is `count / 8 + count % 8`,
/// floored at one. It is still written as a loop over `copy_row_width` because that
/// function is what the trace builder and the sizing pass call, and a future schedule
/// that reads the addresses would otherwise silently diverge from the rows actually
/// built. Every consumer that needs a row count goes through here for the same reason.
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
/// Syscall number for `memset`, the same accelerator run with the read/write
/// timestamp order inverted.
///
/// The spec uses ECALL number `-31`, i.e. `u64::MAX - 30 = 0xFFFF_FFFF_FFFF_FFE1`,
/// which the COPY table puts on the `Ecall` bus as
/// `[lo32, hi32] = [2^32 - 31, 2^32 - 1]`. Must match `syscalls/src/syscalls.rs`.
///
/// COPY decodes the functionality by receiving the syscall number as a line in
/// `is_set` and `is_write`, so the three accepted numbers are exactly `64`, `-30`
/// and `-31` and nothing else is reachable. The bitness of the two flags is what
/// carries the decoding argument.
pub const DMA_MEMSET_SYSCALL_NUMBER: u64 = u64::MAX - 30;

/// The one operand shape a DMA memset ecall may have: the destination trails the
/// source by exactly one wide row.
///
/// This is not a convention, it is what makes the call sound. The accelerator runs
/// an `is_set` call with the write at `T` and the read at `T+1`, so a row's read
/// observes writes the same call already made — which is what propagates the seed.
/// That pins the copied value only while the read resolves to a *different*,
/// already-written address. With `dst == src` the read and the write address the
/// same cell at adjacent timestamps, the memory argument is satisfied by
/// `value == value`, and the eight value lanes become free field elements: a prover
/// could put anything it liked into RAM. The AIR therefore pins `dst = src + 8` on
/// every `is_set` row — as one `ADD`, so the relation holds across the 2^32 limb
/// boundary too — and this constant is what both sides import so the two bounds
/// cannot drift.
pub const DMA_MEMSET_GAP: u64 = 8;

/// Syscall number for the non-constraining `Hint` ecall.
///
/// The host computes a modular inverse or square root and writes it back to the
/// guest, which MUST verify it (e.g. `x·inv == 1`) and recompute in software on a
/// verification failure. The ecall adds no in-circuit correctness constraint of its
/// own — it lets the guest replace an expensive computation with a cheap check,
/// without letting the (prover-chosen) hinted value change the guest's result.
/// ECALL number `-32`, i.e. `u64::MAX - 31`. The spec's ECALL list does not define
/// `hint`, so it takes the first number below the copy group (`-30` memcpy/memmove,
/// `-31` memset) rather than sitting between them.
pub const HINT_SYSCALL_NUMBER: u64 = u64::MAX - 31;

/// Hint operation selector passed in `a0`.
pub const HINT_FIELD_INV: u64 = 0; // secp256k1 base-field inverse (mod p)
pub const HINT_SCALAR_INV: u64 = 1; // secp256k1 scalar-field inverse (mod n)
pub const HINT_FIELD_SQRT: u64 = 2; // secp256k1 base-field square root

/// One past the largest valid hint selector. The prover's HINT table range-checks
/// `a0 < HINT_SELECTOR_BOUND` on the ALU bus to accept exactly the set
/// [`is_valid_hint_selector`] accepts, so both live here rather than being restated
/// independently in the AIR.
pub const HINT_SELECTOR_BOUND: u64 = 3;

/// Whether `hint_id` names a hint [`compute_hint`] can produce. The ecall rejects
/// anything else up front with [`ExecutionError::HintUnknownSelector`].
pub const fn is_valid_hint_selector(hint_id: u64) -> bool {
    matches!(hint_id, HINT_FIELD_INV | HINT_SCALAR_INV | HINT_FIELD_SQRT)
}

// The AIR's range-check and the executor's accepted set must denote the same set: every
// selector below the bound is valid, and the bound itself is not. Appending a selector
// without moving the bound (or vice versa) fails to compile here, instead of making the
// HINT table assert `LT(selector, bound) = 1` against an LT row the builder emits as 0 —
// an unbalanced ALU bus with no algebraic pointer to the cause.
const _: () = {
    let mut id = 0;
    while id < HINT_SELECTOR_BOUND {
        assert!(is_valid_hint_selector(id));
        id += 1;
    }
    assert!(!is_valid_hint_selector(HINT_SELECTOR_BOUND));
};

/// `2^32`. ECSM memory operands must not overflow their lower 32-bit address limb when the
/// largest per-access offset is added: the 32-byte operands reach offset +31 (last byte).
const LOW_LIMB: u64 = 1 << 32;

impl TryFrom<u64> for SyscallNumbers {
    type Error = ();
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(SyscallNumbers::Print),
            2 => Ok(SyscallNumbers::Panic),
            64 => Ok(SyscallNumbers::Commit),
            93 => Ok(SyscallNumbers::Halt),
            v if v == KECCAK_SYSCALL_NUMBER => Ok(SyscallNumbers::KeccakPermute),
            v if v == KECCAK256_SYSCALL_NUMBER => Ok(SyscallNumbers::Keccak256),
            v if v == BLAKE3_SYSCALL_NUMBER => Ok(SyscallNumbers::Blake3Compress),
            v if v == BLAKE3_ABSORB_SYSCALL_NUMBER => Ok(SyscallNumbers::Blake3Absorb),
            v if v == ECSM_SYSCALL_NUMBER => Ok(SyscallNumbers::Ecsm),
            v if v == ECREC_SYSCALL_NUMBER => Ok(SyscallNumbers::Ecrec),
            v if v == SHA256_SYSCALL_NUMBER => Ok(SyscallNumbers::Sha256),
            v if v == ARITH256_SYSCALL_NUMBER => Ok(SyscallNumbers::Arith256),
            v if v == ARITH256_WIDE_SYSCALL_NUMBER => Ok(SyscallNumbers::Arith256Wide),
            v if v == ARITH256_DIV_SYSCALL_NUMBER => Ok(SyscallNumbers::Arith256Div),
            v if v == FP381_SYSCALL_NUMBER => Ok(SyscallNumbers::Fp381),
            v if v == FP254_SYSCALL_NUMBER => Ok(SyscallNumbers::Fp254),
            v if v == FP2_381_SYSCALL_NUMBER => Ok(SyscallNumbers::Fp2Bls381),
            v if v == FP2_254_SYSCALL_NUMBER => Ok(SyscallNumbers::Fp2Bn254),
            v if v == DMA_MEMCPY_SYSCALL_NUMBER => Ok(SyscallNumbers::DmaMemcpy),
            v if v == DMA_MEMSET_SYSCALL_NUMBER => Ok(SyscallNumbers::DmaMemset),
            v if v == HINT_SYSCALL_NUMBER => Ok(SyscallNumbers::Hint),
            _ => Err(()),
        }
    }
}

/// A syscall that drives a specialized in-circuit accelerator chip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Accelerator {
    Keccak,
    /// Keccak-256 of a buffer: the KECCAK chip again, `keccak256_blocks(len)`
    /// rows a call rather than one.
    Keccak256,
    Blake3,
    Ecsm,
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
}

impl SyscallNumbers {
    /// The raw `a7` value this syscall is invoked with. The accelerator numbers
    /// exceed `isize::MAX`, so they can't be enum discriminants.
    pub fn raw(self) -> u64 {
        match self {
            SyscallNumbers::KeccakPermute => KECCAK_SYSCALL_NUMBER,
            SyscallNumbers::Keccak256 => KECCAK256_SYSCALL_NUMBER,
            SyscallNumbers::Blake3Compress => BLAKE3_SYSCALL_NUMBER,
            SyscallNumbers::Blake3Absorb => BLAKE3_ABSORB_SYSCALL_NUMBER,
            SyscallNumbers::Ecsm => ECSM_SYSCALL_NUMBER,
            SyscallNumbers::Ecrec => ECREC_SYSCALL_NUMBER,
            SyscallNumbers::Sha256 => SHA256_SYSCALL_NUMBER,
            SyscallNumbers::Arith256 => ARITH256_SYSCALL_NUMBER,
            SyscallNumbers::Arith256Wide => ARITH256_WIDE_SYSCALL_NUMBER,
            SyscallNumbers::Arith256Div => ARITH256_DIV_SYSCALL_NUMBER,
            SyscallNumbers::Fp381 => FP381_SYSCALL_NUMBER,
            SyscallNumbers::Fp254 => FP254_SYSCALL_NUMBER,
            SyscallNumbers::Fp2Bls381 => FP2_381_SYSCALL_NUMBER,
            SyscallNumbers::Fp2Bn254 => FP2_254_SYSCALL_NUMBER,
            SyscallNumbers::DmaMemcpy => DMA_MEMCPY_SYSCALL_NUMBER,
            SyscallNumbers::DmaMemset => DMA_MEMSET_SYSCALL_NUMBER,
            SyscallNumbers::Hint => HINT_SYSCALL_NUMBER,
            SyscallNumbers::Print => SyscallNumbers::Print as u64,
            SyscallNumbers::Panic => SyscallNumbers::Panic as u64,
            SyscallNumbers::Commit => SyscallNumbers::Commit as u64,
            SyscallNumbers::Halt => SyscallNumbers::Halt as u64,
        }
    }

    /// The accelerator this syscall drives, if any. Exhaustive `match self`:
    /// adding a `SyscallNumbers` variant is a compile error here, so a new
    /// accelerator can't be silently missed by counters that consume this.
    pub fn accelerator(self) -> Option<Accelerator> {
        match self {
            SyscallNumbers::KeccakPermute => Some(Accelerator::Keccak),
            // The same chip, one row per permutation of the call; counters read
            // the permutation count from the log (`src2_val`).
            SyscallNumbers::Keccak256 => Some(Accelerator::Keccak256),
            SyscallNumbers::Blake3Compress => Some(Accelerator::Blake3),
            // Both BLAKE3 syscalls drive the same chip, so they count as one
            // accelerator — a counter that split them would report "BLAKE3
            // calls" that no longer track BLAKE3 rows.
            SyscallNumbers::Blake3Absorb => Some(Accelerator::Blake3),
            SyscallNumbers::Ecsm => Some(Accelerator::Ecsm),
            SyscallNumbers::Ecrec => Some(Accelerator::Ecrec),
            SyscallNumbers::Sha256 => Some(Accelerator::Sha256),
            SyscallNumbers::Arith256 => Some(Accelerator::Arith256),
            SyscallNumbers::Arith256Wide => Some(Accelerator::Arith256Wide),
            SyscallNumbers::Arith256Div => Some(Accelerator::Arith256Div),
            SyscallNumbers::Fp381 => Some(Accelerator::Fp381),
            SyscallNumbers::Fp254 => Some(Accelerator::Fp254),
            SyscallNumbers::Fp2Bls381 => Some(Accelerator::Fp2Bls381),
            SyscallNumbers::Fp2Bn254 => Some(Accelerator::Fp2Bn254),
            SyscallNumbers::DmaMemcpy | SyscallNumbers::DmaMemset => Some(Accelerator::Dma),
            SyscallNumbers::Print
            | SyscallNumbers::Panic
            | SyscallNumbers::Commit
            | SyscallNumbers::Halt
            | SyscallNumbers::Hint => None,
        }
    }
}

/// Reads a 256-bit little-endian value as four doublewords at `addr + 8i`.
fn load_u256_le<M: GuestMemory>(memory: &M, addr: u64) -> Result<[u8; 32], MemoryError> {
    let mut out = [0u8; 32];
    for i in 0..4 {
        let dw = memory.load_doubleword(addr + (i as u64) * 8)?;
        out[i * 8..i * 8 + 8].copy_from_slice(&dw.to_le_bytes());
    }
    Ok(out)
}

/// Writes a 256-bit little-endian value as four doublewords at `addr + 8i`.
fn store_u256_le<M: GuestMemory>(
    memory: &mut M,
    addr: u64,
    bytes: &[u8; 32],
) -> Result<(), MemoryError> {
    for i in 0..4 {
        let mut dw = [0u8; 8];
        dw.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
        memory.store_doubleword(addr + (i as u64) * 8, u64::from_le_bytes(dw))?;
    }
    Ok(())
}

/// Compute a non-constraining hint (modular inverse / sqrt) with the same k256
/// arithmetic the guest verifies against. Input/output are 32-byte big-endian,
/// k256's own serialization — unlike the ECSM ABI, which is little-endian because
/// its chip consumes little-endian limbs. The HINT table only copies these bytes
/// into memory writes, so the order is free to match the consumers.
///
/// On a numeric failure (non-canonical input, no inverse/sqrt) returns zeros. This
/// is NOT a loud failure and must not be treated as one: a guest that takes a hint
/// must check it and recompute the value in software when the check fails, so a
/// zero/garbage hint only costs it extra work — it can never change the guest's
/// result. An *unknown* `hint_id` never reaches here: the ecall
/// dispatch rejects it up front with [`ExecutionError::HintUnknownSelector`], so the
/// `_` arm below is defensive only.
///
/// `pub` so the prover's `collect_hint_ops` can reproduce the exact output value
/// the executor wrote to guest memory (the value is not carried in the CPU log).
pub fn compute_hint(hint_id: u64, in_be: &[u8; 32]) -> [u8; 32] {
    use k256::elliptic_curve::PrimeField;
    let mut fb = k256::FieldBytes::default();
    fb.copy_from_slice(in_be);

    match hint_id {
        HINT_FIELD_INV => {
            let x: Option<k256::FieldElement> = Option::from(k256::FieldElement::from_bytes(&fb));
            match x.and_then(|x| Option::<k256::FieldElement>::from(x.invert())) {
                Some(inv) => inv.to_bytes().into(),
                None => [0u8; 32],
            }
        }
        HINT_SCALAR_INV => {
            let x: Option<k256::Scalar> = Option::from(k256::Scalar::from_repr(fb));
            match x.and_then(|x| Option::<k256::Scalar>::from(x.invert())) {
                Some(inv) => inv.to_bytes().into(),
                None => [0u8; 32],
            }
        }
        HINT_FIELD_SQRT => {
            let x: Option<k256::FieldElement> = Option::from(k256::FieldElement::from_bytes(&fb));
            match x.and_then(|x| Option::<k256::FieldElement>::from(x.sqrt())) {
                Some(r) => r.to_bytes().into(),
                None => [0u8; 32],
            }
        }
        _ => [0u8; 32],
    }
}

/// Checks that a 32-byte operand does not overflow its lower 32-bit address limb:
/// `(addr mod 2^32) + max_offset < 2^32`. Tables that send an address to the memory
/// bus as a `[lo32, hi32]` pair with the per-access offset added to `lo32` alone
/// cannot represent a carry into `hi32`, so an operand straddling the limb boundary
/// makes the trace unprovable. Used by the ECSM and Hint ecalls.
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
                let new_pc = jalr_target(base_value, offset);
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
                registers.write(dst, pc.wrapping_add(REGULAR_PC_UPDATE))?;
                Log {
                    current_pc: pc,
                    next_pc: pc_relative(pc, offset),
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
                    pc_relative(pc, offset)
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
            Instruction::CSR {
                csr: _,
                src: _,
                dst: _,
                op: _,
            } => {
                // Todo: CSR are currently no-ops
                Log {
                    current_pc: pc,
                    next_pc: pc.wrapping_add(REGULAR_PC_UPDATE),
                    src1_val: 0,
                    src2_val: 0,
                    dst_val: 0,
                }
            }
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
                    SyscallNumbers::KeccakPermute => {
                        // keccak-f[1600] permutation on 200 bytes (25 × u64) at address in x10
                        let state_addr = registers.read(10)?;
                        if !state_addr.is_multiple_of(8) {
                            return Err(ExecutionError::UnalignedKeccakStateAddress(state_addr));
                        }
                        state_addr
                            .checked_add(KECCAK_STATE_BYTES - 1)
                            .ok_or(ExecutionError::KeccakStateAddressOverflow(state_addr))?;

                        let mut state = [0u64; 25];
                        for (i, lane) in state.iter_mut().enumerate() {
                            let lane_addr = state_addr
                                .checked_add((i as u64) * 8)
                                .ok_or(ExecutionError::KeccakStateAddressOverflow(state_addr))?;
                            *lane = memory.load_doubleword(lane_addr)?;
                        }
                        keccak_f1600(&mut state);
                        for (i, &lane) in state.iter().enumerate() {
                            let lane_addr = state_addr
                                .checked_add((i as u64) * 8)
                                .ok_or(ExecutionError::KeccakStateAddressOverflow(state_addr))?;
                            memory.store_doubleword(lane_addr, lane)?;
                        }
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
                        // recovers x10..x12 from the register state, like ECSM and
                        // HINT.
                    }
                    SyscallNumbers::Blake3Compress => {
                        // BLAKE3 6-round compression on a 176-byte region at the
                        // address in x10 (layout: see BLAKE3_SYSCALL_NUMBER docs).
                        let state_addr = registers.read(10)?;
                        if !state_addr.is_multiple_of(8) {
                            return Err(ExecutionError::UnalignedBlake3StateAddress(state_addr));
                        }
                        state_addr
                            .checked_add(BLAKE3_STATE_BYTES - 1)
                            .ok_or(ExecutionError::Blake3StateAddressOverflow(state_addr))?;

                        // Input: 14 dwords = h[8] | m[16] | t | (block_len, flags),
                        // each dword two little-endian u32 words.
                        let mut words = [0u32; 28];
                        for k in 0..14 {
                            let dw = memory.load_doubleword(state_addr + (k as u64) * 8)?;
                            words[2 * k] = dw as u32;
                            words[2 * k + 1] = (dw >> 32) as u32;
                        }
                        let h: [u32; 8] = words[0..8].try_into().unwrap();
                        let m: [u32; 16] = words[8..24].try_into().unwrap();
                        let t = (words[24] as u64) | ((words[25] as u64) << 32);
                        let block_len = words[26];
                        let flags = words[27];

                        let out = blake3_compress_6round(&h, &m, t, block_len, flags);
                        for k in 0..8 {
                            let dw = (out[2 * k] as u64) | ((out[2 * k + 1] as u64) << 32);
                            memory.store_doubleword(
                                state_addr + (BLAKE3_OUT_DWORDS + k as u64) * 8,
                                dw,
                            )?;
                        }
                    }
                    SyscallNumbers::Blake3Absorb => {
                        // Chained absorb: fold `num_blocks` consecutive 64-byte
                        // blocks into the chaining value in one ecall. Layout and
                        // register roles: see BLAKE3_ABSORB_SYSCALL_NUMBER.
                        let ctrl_addr = registers.read(10)?;
                        let msg_addr = registers.read(11)?;
                        let num_blocks = registers.read(12)?;
                        let first_flags = registers.read(13)?;

                        if !ctrl_addr.is_multiple_of(8) {
                            return Err(ExecutionError::UnalignedBlake3AbsorbAddress(ctrl_addr));
                        }
                        if !msg_addr.is_multiple_of(8) {
                            return Err(ExecutionError::UnalignedBlake3AbsorbAddress(msg_addr));
                        }
                        if num_blocks == 0 || num_blocks > BLAKE3_ABSORB_MAX_BLOCKS {
                            return Err(ExecutionError::Blake3AbsorbBlockCountOutOfRange(
                                num_blocks,
                            ));
                        }
                        // The chip's flags column is one 32-bit word.
                        if first_flags > u32::MAX as u64 {
                            return Err(ExecutionError::Blake3AbsorbFlagsOutOfRange(first_flags));
                        }

                        let ctrl_bytes = BLAKE3_ABSORB_CTRL_DWORDS * 8;
                        // Unreachable today — the cap above bounds this by
                        // 2^16 · 64 = 4 MiB — and kept anyway, so that raising
                        // BLAKE3_ABSORB_MAX_BLOCKS cannot silently turn a
                        // multiply into a wrap. The tests reach the address
                        // overflow below, not this arm.
                        let msg_bytes = num_blocks
                            .checked_mul(BLAKE3_BLOCK_BYTES)
                            .ok_or(ExecutionError::Blake3AbsorbAddressOverflow(msg_addr))?;
                        // The LAST addressable byte of each region, kept rather
                        // than discarded: the overlap test below is written on
                        // these, so it cannot overflow on a guest-chosen address.
                        // (`end = addr + bytes` would: a region ending exactly at
                        // 2^64 wraps to 0, which panics in a debug build and in
                        // release silently reports "no overlap" for regions that
                        // do overlap.)
                        let ctrl_last = ctrl_addr
                            .checked_add(ctrl_bytes - 1)
                            .ok_or(ExecutionError::Blake3AbsorbAddressOverflow(ctrl_addr))?;
                        let msg_last = msg_addr
                            .checked_add(msg_bytes - 1)
                            .ok_or(ExecutionError::Blake3AbsorbAddressOverflow(msg_addr))?;

                        // Every access of one absorb carries the same timestamp,
                        // so an address touched by both regions would be accessed
                        // twice at that timestamp and the MEMW consistency
                        // argument could not order the pair. Reject rather than
                        // emit a trace the prover cannot close.
                        if ctrl_addr <= msg_last && msg_addr <= ctrl_last {
                            return Err(ExecutionError::Blake3AbsorbRegionOverlap);
                        }

                        // cv_in: dwords 0..4 of the control region.
                        let mut cv = [0u32; 8];
                        for k in 0..4u64 {
                            let dw = memory.load_doubleword(ctrl_addr + k * 8)?;
                            cv[2 * k as usize] = dw as u32;
                            cv[2 * k as usize + 1] = (dw >> 32) as u32;
                        }

                        for i in 0..num_blocks {
                            let block_addr = msg_addr + i * BLAKE3_BLOCK_BYTES;
                            let mut m = [0u32; 16];
                            for k in 0..8u64 {
                                let dw = memory.load_doubleword(block_addr + k * 8)?;
                                m[2 * k as usize] = dw as u32;
                                m[2 * k as usize + 1] = (dw >> 32) as u32;
                            }
                            cv = blake3_absorb_step_6round(
                                &cv,
                                &m,
                                if i == 0 { first_flags as u32 } else { 0 },
                            );
                        }

                        // cv_out: dwords 4..8 of the control region.
                        for k in 0..4u64 {
                            let dw = (cv[2 * k as usize] as u64)
                                | ((cv[2 * k as usize + 1] as u64) << 32);
                            memory.store_doubleword(
                                ctrl_addr + (BLAKE3_ABSORB_CV_OUT_DWORD + k) * 8,
                                dw,
                            )?;
                        }

                        // Logged for the CPU row the way the other accelerators
                        // log theirs. Both are inert today: `EcallEbreak`'s
                        // decode writes no register, and `CpuOperation::from_log`
                        // reads `dst_val` only under the Commit classification.
                        // They are here for the absorb classification the chip
                        // will add, which — like ECSM and HINT — will recover
                        // x10..x13 from the register state rather than the log.
                    }
                    SyscallNumbers::Ecsm => {
                        // ECSM(-11): k×G on secp256k1.
                        // x10 = addr to write xR, x11 = addr of xG, x12 = addr of k.
                        // xG, k, xR are 32-byte little-endian values; xG and xR must be
                        // canonical field elements and k must be in [1, N).
                        let addr_xr = registers.read(10)?;
                        let addr_xg = registers.read(11)?;
                        let addr_k = registers.read(12)?;
                        if !addr_limb_ok(addr_xg, 31)
                            || !addr_limb_ok(addr_xr, 31)
                            || !addr_limb_ok(addr_k, 31)
                        {
                            return Err(ExecutionError::EcsmAddressOverflow);
                        }
                        // xG and k must occupy disjoint 32-byte regions. The trace builder
                        // reads each operand as unaligned doubleword MEMW accesses (xG at T,
                        // k at T+1); if the regions overlap, the same address is touched at
                        // both timestamps and the MEMW consistency argument can't prove the
                        // access chain. The loaded values would still be well-defined — this
                        // guard is about trace provability, not correctness of the multiply.
                        // xR may alias either: its accesses are at a later timestamp.
                        if addr_xg.abs_diff(addr_k) < 32 {
                            return Err(ExecutionError::EcsmOperandOverlap);
                        }
                        let xg = load_u256_le(memory, addr_xg)?;
                        let k = load_u256_le(memory, addr_k)?;
                        let xr = ecsm::scalar_mul_x(&k, &xg)?;
                        store_u256_le(memory, addr_xr, &xr)?;
                        // Carry addr_xG/addr_k in the CPU log; addr_xR is recovered from x10
                        // by the ECSM register-read path in the trace builder.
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
                        // exactly when.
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
                        // The signature is read at T and the hash at T + 1, as unaligned
                        // doubleword MEMW accesses: the two regions must be disjoint, for
                        // the same trace-provability reason as ECSM's operands.
                        if addr_sig < addr_msg.wrapping_add(32)
                            && addr_msg < addr_sig.wrapping_add(64)
                        {
                            return Err(ExecutionError::EcrecOperandOverlap);
                        }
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
                        if n > DMA_MEMCPY_MAX_BYTES {
                            return Err(ExecutionError::DmaChunkTooLarge(n));
                        }
                        dst.checked_add(n).ok_or(MemoryError::AddressOverflow)?;
                        src.checked_add(n).ok_or(MemoryError::AddressOverflow)?;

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
                        if n > DMA_MEMCPY_MAX_BYTES {
                            return Err(ExecutionError::DmaChunkTooLarge(n));
                        }
                        dst.checked_add(n).ok_or(MemoryError::AddressOverflow)?;
                        src.checked_add(n).ok_or(MemoryError::AddressOverflow)?;

                        // The operand contract, enforced unconditionally so that the
                        // executions this accepts are exactly the ones the AIR can
                        // prove. `copy:c:set_gap` is a full 64-bit `ADD`, carries and
                        // all, so a range whose low limb carries into the high one is
                        // provable and needs no guard of its own here.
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
                    SyscallNumbers::Hint => {
                        // Non-constraining hint: host computes a modular inverse/sqrt
                        // and writes it to the guest, which verifies it (and falls back
                        // to software on failure). a0 = hint_id, a1 = input addr
                        // (32-byte BE), a2 = output addr. The `_le` helpers only move
                        // bytes in address order, which is what a raw big-endian buffer
                        // needs.
                        let hint_id = registers.read(10)?;
                        let in_addr = registers.read(11)?;
                        let out_addr = registers.read(12)?;
                        // Reject an unrecognized selector up front: an unknown `hint_id`
                        // would otherwise silently produce a zero output (see
                        // `compute_hint`), indistinguishable from a legitimate numeric
                        // failure. Fail loudly instead so a guest bug surfaces here.
                        if !is_valid_hint_selector(hint_id) {
                            return Err(ExecutionError::HintUnknownSelector(hint_id));
                        }
                        // Both operands are bounded so their 32-byte ranges cannot cross the
                        // 2^32 limb boundary, and the HINT table range-checks both low limbs
                        // against the same bound (`HINT_ADDR_LIMB_BOUND`) so the AIR accepts
                        // exactly what this rejects. The memory bus does not do that job on
                        // its own: it bounds `out_addr` only to 2^32 - 25, because the write
                        // bases are `out_addr_lo + 8i` and MEMW's carry columns resolve the
                        // bytes past the largest base. `in_addr` is not on the bus at all
                        // (the input read is not modeled). Bounding both also keeps
                        // `load_u256_le`/`store_u256_le` from overflowing their address
                        // arithmetic.
                        if !addr_limb_ok(in_addr, 31) || !addr_limb_ok(out_addr, 31) {
                            return Err(ExecutionError::HintAddressOverflow);
                        }
                        let input = load_u256_le(memory, in_addr)?;
                        let output = compute_hint(hint_id, &input);
                        store_u256_le(memory, out_addr, &output)?;
                    }
                    SyscallNumbers::Halt => {
                        // halt: `ecall_log` sets the next pc to 0 and logs a7.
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
        SyscallNumbers::KeccakPermute | SyscallNumbers::Blake3Compress => (r(10), 0, None),
        SyscallNumbers::Keccak256 => (keccak256_blocks(r(11)), r(10), None),
        SyscallNumbers::Blake3Absorb => (r(10), r(11), None),
        SyscallNumbers::Ecsm
        | SyscallNumbers::Ecrec
        | SyscallNumbers::Hint
        | SyscallNumbers::Arith256
        | SyscallNumbers::Arith256Wide
        | SyscallNumbers::Arith256Div
        | SyscallNumbers::Fp381
        | SyscallNumbers::Fp2Bls381
        | SyscallNumbers::Fp254
        | SyscallNumbers::Fp2Bn254 => (r(11), r(12), None),
        SyscallNumbers::Sha256 => (r(10), r(11), None),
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
    #[error("Panic called with message: {0}")]
    Panic(String),
    #[error("Incorrect message encoding")]
    IncorrectMessage,
    #[error("Invalid W-suffix operation: {0:?}")]
    InvalidWSuffixOperation(ArithOp),
    #[error("Invalid commit fd: expected 1 (stdout), got {0}")]
    InvalidCommitFd(u64),
    #[error("Unaligned Keccak state address: {0:#018x}")]
    UnalignedKeccakStateAddress(u64),
    #[error("Keccak state address range overflows: {0:#018x}")]
    KeccakStateAddressOverflow(u64),
    #[error(
        "Keccak-256 operands cross a 2^32 address-word boundary: ptr {ptr:#x}, len {len}, out {out:#x}"
    )]
    Keccak256AddressOverflow { ptr: u64, len: u64, out: u64 },
    #[error("Unaligned BLAKE3 state address: {0:#018x}")]
    UnalignedBlake3StateAddress(u64),
    #[error("BLAKE3 state address range overflows: {0:#018x}")]
    Blake3StateAddressOverflow(u64),
    #[error("Unaligned BLAKE3 absorb address: {0:#018x}")]
    UnalignedBlake3AbsorbAddress(u64),
    #[error("BLAKE3 absorb address range overflows: {0:#018x}")]
    Blake3AbsorbAddressOverflow(u64),
    #[error("BLAKE3 absorb block count out of range: {0}")]
    Blake3AbsorbBlockCountOutOfRange(u64),
    #[error("BLAKE3 absorb first_flags exceeds 32 bits: {0:#018x}")]
    Blake3AbsorbFlagsOutOfRange(u64),
    #[error("BLAKE3 absorb control and message regions overlap")]
    Blake3AbsorbRegionOverlap,
    #[error("ECSM address range overflows the lower 32-bit limb")]
    EcsmAddressOverflow,
    #[error("ECSM xG and k operand ranges overlap")]
    EcsmOperandOverlap,
    #[error("ECREC address range overflows the lower 32-bit limb")]
    EcrecAddressOverflow,
    #[error("ECREC signature and message hash ranges overlap")]
    EcrecOperandOverlap,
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
    #[error("Hint address range overflows the lower 32-bit limb")]
    HintAddressOverflow,
    #[error("Unknown hint selector: {0}")]
    HintUnknownSelector(u64),
    #[error("ECSM scalar multiplication error: {0}")]
    Ecsm(#[from] ecsm::EcsmError),
    #[error("{0}")]
    Arith256(crate::arith::ArithRefusal),
    #[error("{0}")]
    FieldCall(crate::fp381::FieldRefusal),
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

// =============================================================================
// BLAKE3 6-round compression (internal variant)
// =============================================================================
//
// A Rust port of the validated oracle `tooling/blake3-second-source/blake3-oracle/blake3_ref.py`
// with `rounds = 6` fixed. This is the **6-round internal variant** — NOT
// standard BLAKE3 (7 rounds); its security rests on the named 6-round
// assumption recorded in `thoughts/blake3/blake3-chip/DESIGN.md`. Differentially
// tested against the oracle's canonical 6-round vectors (pinned in
// `tooling/blake3-second-source/blake3-oracle/canonical_6round_vectors.json`, themselves
// validated against the official `blake3` crate).

/// The BLAKE3 IV (identical to SHA-256's initial state). `IV[0..4]` seeds
/// `v[8..12]` of the compression working state.
pub const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

/// The BLAKE3 message-schedule permutation, applied between rounds
/// (`m'[i] = m[MSG_PERMUTATION[i]]`).
pub const BLAKE3_MSG_PERMUTATION: [usize; 16] =
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// Rounds of the internal variant. 6, per the design; standard BLAKE3 is 7.
pub const BLAKE3_ROUNDS: usize = 6;

/// The BLAKE3 quarter-round G (spec §2.1).
#[inline]
fn blake3_g(v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(mx);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(12);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(my);
    v[d] = (v[d] ^ v[a]).rotate_right(8);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(7);
}

/// The BLAKE3 compression function `f` at 6 rounds (spec §2.2, oracle §2.4).
///
/// State init: `v[0..8] = h`, `v[8..12] = IV[0..4]`, `v[12] = t as u32`,
/// `v[13] = (t >> 32) as u32`, `v[14] = block_len`, `v[15] = flags`. Six
/// rounds of 8 G-calls (4 columns then 4 diagonals), permuting the message
/// schedule between rounds (`r < rounds - 1`, i.e. 5 permutes — the trailing
/// permute is never consumed). Feed-forward: `out[i] = v[i] ^ v[i+8]`,
/// `out[i+8] = v[i+8] ^ h[i]`. The truncated chaining value is `out[0..8]`.
pub fn blake3_compress_6round(
    h: &[u32; 8],
    m: &[u32; 16],
    t: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut v: [u32; 16] = [
        h[0],
        h[1],
        h[2],
        h[3],
        h[4],
        h[5],
        h[6],
        h[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        t as u32,
        (t >> 32) as u32,
        block_len,
        flags,
    ];

    let mut m = *m;
    for r in 0..BLAKE3_ROUNDS {
        // Mix the columns.
        blake3_g(&mut v, 0, 4, 8, 12, m[0], m[1]);
        blake3_g(&mut v, 1, 5, 9, 13, m[2], m[3]);
        blake3_g(&mut v, 2, 6, 10, 14, m[4], m[5]);
        blake3_g(&mut v, 3, 7, 11, 15, m[6], m[7]);
        // Mix the diagonals.
        blake3_g(&mut v, 0, 5, 10, 15, m[8], m[9]);
        blake3_g(&mut v, 1, 6, 11, 12, m[10], m[11]);
        blake3_g(&mut v, 2, 7, 8, 13, m[12], m[13]);
        blake3_g(&mut v, 3, 4, 9, 14, m[14], m[15]);
        // Permute between rounds; the permute after the last round is never
        // consumed (oracle: `r < rounds - 1`).
        if r < BLAKE3_ROUNDS - 1 {
            let prev = m;
            for (i, &p) in BLAKE3_MSG_PERMUTATION.iter().enumerate() {
                m[i] = prev[p];
            }
        }
    }

    let mut out = [0u32; 16];
    for i in 0..8 {
        out[i] = v[i] ^ v[i + 8];
        out[i + 8] = v[i + 8] ^ h[i];
    }
    out
}

/// One block of a chained absorb: compress `m` into `cv` under the absorb
/// schedule and return the truncated chaining value.
///
/// The schedule — `t = 0`, `block_len = 64` — is the absorb ABI's, applied to
/// every block of a run. It is the interior shape of `crypto`'s `Blake3Chain`
/// framing, restated here because `executor` does not depend on `crypto`;
/// [`blake3_absorb_chain_6round`] is where that restatement is gated.
pub fn blake3_absorb_step_6round(cv: &[u32; 8], m: &[u32; 16], flags: u32) -> [u32; 8] {
    let out = blake3_compress_6round(cv, m, 0, BLAKE3_BLOCK_BYTES as u32, flags);
    let mut next = [0u32; 8];
    next.copy_from_slice(&out[..8]);
    next
}

/// ★ The absorb ecall's semantics, as a pure function over whole blocks.
///
/// `first_flags` lands on block 0 and every later block carries `0`. The syscall
/// handler is this loop reading its blocks out of VM memory, and the prover's
/// trace builder is this loop again over one row per block — so this is the
/// single object all three agree on, and the one a parity test can drive.
///
/// **This is a second framing and is treated as one.** `crypto`'s `Blake3Chain`
/// owns the flag schedule (`block_flags`: `CHUNK_START` on the first block,
/// `CHUNK_END | ROOT` and the true byte count on the last). This function
/// restates the *interior* of that schedule — full blocks, no flags after the
/// first — because `executor` cannot call `crypto`. What makes the restatement
/// safe is not that it looks right: it is that a guest's `Blake3Chain` drives
/// this for every block but its last, and the parity tests check the composite
/// against `Blake3Chain` over exhaustive message lengths. A drift in either the
/// flags or the `block_len` moves the digest and fails those tests.
pub fn blake3_absorb_chain_6round(
    cv_in: &[u32; 8],
    blocks: &[[u32; 16]],
    first_flags: u32,
) -> [u32; 8] {
    let mut cv = *cv_in;
    for (i, m) in blocks.iter().enumerate() {
        cv = blake3_absorb_step_6round(&cv, m, if i == 0 { first_flags } else { 0 });
    }
    cv
}
