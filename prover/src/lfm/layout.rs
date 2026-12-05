//! Preprocessed instruction layouts shared by the compiler, admission validator and AIRs. Each
//! group's commitment binds its addresses, selectors, multiplicities and constants. Value columns
//! start at `PREP_WIDTH`.

/// `LFM_CONST` — pooled constants and immediates.
pub mod const_ {
    pub const ADDR: usize = 0;
    pub const V0: usize = 1; // .. V3 = 4
    pub const MULT: usize = 5;
    pub const PREP_WIDTH: usize = 6;
}

/// `LFM_BALU` — Goldilocks ALU.
pub mod balu {
    pub const A_ADDR: usize = 0;
    pub const B_ADDR: usize = 1;
    pub const C_ADDR: usize = 2;
    pub const OUT_ADDR: usize = 3;
    pub const SEL_ADD: usize = 4;
    pub const SEL_SUB: usize = 5;
    pub const SEL_MUL: usize = 6;
    pub const SEL_DIV: usize = 7;
    pub const SEL_MULADD: usize = 8;
    pub const MULT: usize = 9;
    pub const PREP_WIDTH: usize = 10;
    pub const NUM_SELECTORS: usize = 5;
}

/// `LFM_XALU` — Fp3 ALU (word lanes 0–2, `w³ = 2`).
pub mod xalu {
    pub const A_ADDR: usize = 0;
    pub const B_ADDR: usize = 1;
    pub const C_ADDR: usize = 2;
    pub const OUT_ADDR: usize = 3;
    pub const SEL_ADD: usize = 4;
    pub const SEL_SUB: usize = 5;
    pub const SEL_MUL: usize = 6;
    pub const SEL_DIV: usize = 7;
    pub const SEL_MULADD: usize = 8;
    pub const SEL_MULBASE: usize = 9;
    pub const MULT: usize = 10;
    pub const PREP_WIDTH: usize = 11;
    pub const NUM_SELECTORS: usize = 6;
}

/// `LFM_SELECT` — conditional cell swap.
pub mod select {
    pub const BIT_ADDR: usize = 0;
    pub const INL_ADDR: usize = 1;
    pub const INR_ADDR: usize = 2;
    pub const OUTL_ADDR: usize = 3;
    pub const OUTR_ADDR: usize = 4;
    pub const MULT_L: usize = 5;
    pub const MULT_R: usize = 6;
    pub const IS_REAL: usize = 7;
    pub const PREP_WIDTH: usize = 8;
}

/// `LEAN_MUX` — a one-output select (`Instr::Mux`), a lean table of the
/// W-LFM prover: one row an instruction.
pub mod mux {
    pub const BIT_ADDR: usize = 0;
    pub const INL_ADDR: usize = 1;
    pub const INR_ADDR: usize = 2;
    pub const OUT_ADDR: usize = 3;
    pub const MULT: usize = 4;
    pub const IS_REAL: usize = 5;
    pub const PREP_WIDTH: usize = 6;
}

/// `LEAN_CAP` — an authenticated Merkle cap as a lookup table
/// (`Instr::CapTable`), a lean table of the W-LFM prover: one row a cap node.
/// `H_ADDR` / `H_MULT` (the handle's write) are set on a table's index-0 row
/// only.
pub mod cap {
    pub const TAG: usize = 0;
    pub const INDEX: usize = 1;
    pub const NODE_ADDR: usize = 2;
    pub const H_ADDR: usize = 3;
    pub const H_MULT: usize = 4;
    pub const IS_REAL: usize = 5;
    pub const PREP_WIDTH: usize = 6;
}

/// `LEAN_CAP_READ` — one read of a cap table at a computed index
/// (`Instr::CapRead`), a lean table of the W-LFM prover: one row a read.
pub mod cap_read {
    pub const HANDLE_ADDR: usize = 0;
    pub const INDEX_ADDR: usize = 1;
    pub const OUT_ADDR: usize = 2;
    pub const MULT: usize = 3;
    pub const IS_REAL: usize = 4;
    pub const PREP_WIDTH: usize = 5;
}

/// `LFM_BITDEC` — canonical 64-bit decomposition. Per-bit pairs
/// `(BIT_ADDR_i, MULT_i)` at `2 + 2i` / `3 + 2i`.
pub mod bitdec {
    pub const IN_ADDR: usize = 0;
    pub const IS_REAL: usize = 1;
    pub const NUM_BITS: usize = 64;
    pub const fn bit_addr(i: usize) -> usize {
        2 + 2 * i
    }
    pub const fn bit_mult(i: usize) -> usize {
        3 + 2 * i
    }
    /// Send the two big-endian halves as linear forms over `BitDec` bit columns. Bus coefficients
    /// do the byte swap without value columns.
    pub const HALF0_ADDR: usize = 2 + 2 * NUM_BITS; // 130
    pub const HALF0_MULT: usize = HALF0_ADDR + 1;
    pub const HALF1_ADDR: usize = HALF0_ADDR + 2;
    pub const HALF1_MULT: usize = HALF0_ADDR + 3;
    pub const PREP_WIDTH: usize = 2 + 2 * NUM_BITS + 4; // 134
}

/// `LFM_HASH` — the hash chiplet (frozen tuple contract).
///
/// Four mode selectors, all preprocessed, at most one of them set:
///
/// | selector | shape | domain |
/// |---|---|---|
/// | `MODE_C` | 2 cells → 1 | Merkle parent / 2-to-1 compress |
/// | `MODE_T` | 2 cells → 1 | a Fiat–Shamir transcript step |
/// | `MODE_L` | **1 cell → 1** | a **leaf** over four arbitrary FIELD ELEMENTS† |
/// | `MODE_P` | 3 cells → 3 | the full permutation |
///
/// Being preprocessed is what makes them trustworthy: a row's mode is fixed by
/// its position in the committed instruction group, so a prover chooses neither
/// which domain a row hashes in nor which input semantics it has.
///
/// † The mode is a shape the machine offers; whether a leaf and a parent are
/// actually different FUNCTIONS is the hasher's business. BLAKE3 separates them
/// by tag, and a single-domain hasher does not — see `LfmHasher::leaf_out`.
pub mod hash {
    pub const IN_ADDR0: usize = 0;
    pub const IN_ADDR1: usize = 1;
    pub const IN_ADDR2: usize = 2;
    pub const OUT_ADDR0: usize = 3;
    pub const OUT_ADDR1: usize = 4;
    pub const OUT_ADDR2: usize = 5;
    pub const MODE_C: usize = 6;
    pub const MODE_P: usize = 7;
    /// Keep the transcript selector in the selector run. Permute retains its own meaning under
    /// hashers that support it.
    pub const MODE_T: usize = 8;
    /// Select felt-input leaf semantics. BLAKE3 hashes the checked halves of four arbitrary
    /// Goldilocks elements under `"LFML"`. Keep this column in the selector run.
    pub const MODE_L: usize = 9;
    /// Mode selectors, contiguous from [`MODE_C`]: exactly one is set on a real
    /// row.
    pub const NUM_SELECTORS: usize = 4;
    pub const MULT0: usize = 10;
    pub const MULT1: usize = 11;
    pub const MULT2: usize = 12;
    pub const PREP_WIDTH: usize = 13;
}

/// `LFM_KECCAK` — the keccak-f[1600] adapter: binds 13 machine words of state
/// to the production `KECCAK_RND` family's two `Keccak`-bus tokens.
///
/// A keccak lane is a `u64`, which is **not** felt-representable (values in
/// `[p, 2^64)` exist), so machine-side keccak state travels as `u32` halves,
/// one half per felt lane: 25 lanes = 50 halves = 13 words of 4 lanes, with the
/// last word's top two lanes unused (tuple constants — see `chips::keccak`).
pub mod keccak {
    /// Low 32 bits of the row's tag (matches `KECCAK_RND`'s `DWordWL` timestamp).
    pub const TAG_LO: usize = 0;
    /// High 32 bits of the row's tag.
    pub const TAG_HI: usize = 1;
    /// Machine words per keccak state: `ceil(50 / 4)`.
    pub const NUM_WORDS: usize = 13;
    /// `u32` halves per keccak state: `2 × 25`.
    pub const NUM_HALVES: usize = 50;
    /// Half slots the words provide: `4 × NUM_WORDS`. The top
    /// `WORD_SLOTS − NUM_HALVES = 2` are unused and pinned to zero on the bus.
    pub const WORD_SLOTS: usize = 4 * NUM_WORDS;
    /// Sponge rate for keccak256: 136 bytes = 17 lanes = 34 halves.
    pub const RATE_BYTES: usize = 136;
    pub const RATE_LANES: usize = 17;
    pub const BLOCK_HALVES: usize = RATE_BYTES / 4; // 34
    /// Machine words per rate block: `ceil(34 / 4)`. The top
    /// `4 * BLOCK_WORDS − BLOCK_HALVES = 2` half slots are unused.
    pub const BLOCK_WORDS: usize = BLOCK_HALVES.div_ceil(4); // 9

    pub const IN_ADDR0: usize = 2; // ..IN_ADDR12 = 14
    pub const OUT_ADDR0: usize = IN_ADDR0 + NUM_WORDS; // 15 ..27
    pub const MULT0: usize = OUT_ADDR0 + NUM_WORDS; // 28 ..40
    pub const BLOCK_ADDR0: usize = MULT0 + NUM_WORDS; // 41 ..49
    /// One-hot mode selectors. Their sum is the row's is-real flag, so a
    /// padding row (both zero) emits no bus tokens.
    pub const MODE_PERM: usize = BLOCK_ADDR0 + BLOCK_WORDS; // 50
    pub const MODE_ABSORB: usize = MODE_PERM + 1; // 51
    /// Send the digest with byte order reversed for the transcript's return value and next prefix.
    /// The existing byte recomposition supplies the reversed words.
    pub const REV_ADDR0: usize = MODE_ABSORB + 1; // 52
    pub const REV_ADDR1: usize = REV_ADDR0 + 1; // 53
    pub const REV_MULT0: usize = REV_ADDR1 + 1; // 54
    pub const REV_MULT1: usize = REV_MULT0 + 1; // 55
    pub const PREP_WIDTH: usize = REV_MULT1 + 1; // 56

    /// Machine words in a keccak256 digest: 32 bytes = 8 halves.
    pub const DIGEST_WORDS: usize = 2;

    pub const fn rev_addr(word: usize) -> usize {
        REV_ADDR0 + word
    }
    pub const fn rev_mult(word: usize) -> usize {
        REV_MULT0 + word
    }

    pub const fn in_addr(word: usize) -> usize {
        IN_ADDR0 + word
    }
    pub const fn out_addr(word: usize) -> usize {
        OUT_ADDR0 + word
    }
    /// Write-multiplicity of output word `word`.
    pub const fn mult(word: usize) -> usize {
        MULT0 + word
    }
    /// Address of rate-block word `word` (absorb rows only).
    pub const fn block_addr(word: usize) -> usize {
        BLOCK_ADDR0 + word
    }

    /// Use the preprocessed row ordinal to bind each Keccak request to its reply. Tags must be
    /// unique or replies can swap while the bus balances. The admission validator checks uniqueness
    /// independently.
    pub const fn tag_for_row(row: usize) -> u64 {
        row as u64 + 1
    }
}

/// `LFM_BLAKE3` — the BLAKE3 compression chip: seven machine words of
/// `h[8] ‖ m[16] ‖ (t_lo, t_hi, block_len, flags)` in, four words of
/// `out[0..16]` out.
///
/// Every input `u32` travels as one felt lane, four lanes to a machine word,
/// and 28 divides by 4 exactly — so unlike [`keccak`] there are **no spare half
/// slots** to pin as tuple constants and no `KeccakSpareLaneNonZero` analogue.
/// A lane at or above `2^32` is still rejected: the chip recomposes each `u32`
/// from four BITWISE-constrained byte columns, so no such value exists on the
/// AIR side.
///
/// This module holds the *instruction column group* — addresses,
/// multiplicities, the is-real flag — the same split [`keccak`] uses. The
/// mixing core's value columns stay with the chip, in `blake3_chip::cols`,
/// which re-exports everything here so there is one set of constants.
pub mod blake3 {
    /// `u32` words the chip reads: `h[8] | m[16] | t_lo | t_hi | block_len | flags`.
    pub const IN_U32: usize = 28;
    /// `u32` words the chip writes: the full 16-word compression output.
    pub const OUT_U32: usize = 16;
    /// Machine words read (four `u32` lanes each). 28 / 4 divides exactly.
    pub const IN_WORDS: usize = IN_U32 / 4; // 7
    /// Machine words written. 16 / 4 divides exactly.
    pub const OUT_WORDS: usize = OUT_U32 / 4; // 4

    /// The 32-byte digest is the low eight output lanes, in the first two machine words.
    pub const DIGEST_WORDS: usize = 2;

    pub const IN_ADDR0: usize = 0; // ..IN_ADDR6 = 6
    pub const OUT_ADDR0: usize = IN_ADDR0 + IN_WORDS; // 7 ..10
    /// Read count of each output word (its LogUp send multiplicity).
    pub const MULT0: usize = OUT_ADDR0 + OUT_WORDS; // 11 ..14
    /// Send two reversed digest words for the transcript's squeeze return and reabsorption. Reuse
    /// the existing byte columns.
    pub const REV_ADDR0: usize = MULT0 + OUT_WORDS; // 15, 16
    pub const REV_MULT0: usize = REV_ADDR0 + DIGEST_WORDS; // 17, 18
    /// Is-real flag: gates every constraint, every read and every write.
    pub const MU: usize = REV_MULT0 + DIGEST_WORDS; // 19
    pub const PREP_WIDTH: usize = MU + 1; // 20

    pub const fn in_addr(word: usize) -> usize {
        IN_ADDR0 + word
    }
    pub const fn out_addr(word: usize) -> usize {
        OUT_ADDR0 + word
    }
    /// Write-multiplicity of output word `word`.
    pub const fn mult(word: usize) -> usize {
        MULT0 + word
    }
    pub const fn rev_addr(word: usize) -> usize {
        REV_ADDR0 + word
    }
    pub const fn rev_mult(word: usize) -> usize {
        REV_MULT0 + word
    }
}

/// `B3L_HEAD` — one standard 7-round BLAKE3 compression on the lean tables
/// ([`super::instr::Instr::B3l`]): the head row's instruction group. One row a
/// compression; the round rows' group ([`b3l::round`]) follows from it.
///
/// The compression always runs at counter `t = 0` — every message the block
/// format hashes is one chunk that never ends (`crypto::hash::blake3::chain`) —
/// so the counter is a constant of the chip, not a column. `block_len` and
/// `flags` are emit-time constants, hence instruction columns.
pub mod b3l {
    /// Is-real flag: gates every read, write and lookup of the row.
    pub const MU: usize = 0;
    /// The compression's tag on the round chain: its row ordinal + 1
    /// ([`tag_for_row`]), so uniqueness is structural.
    pub const TAG: usize = 1;
    /// The chaining value is BLAKE3's IV (no `h` read).
    pub const IVF: usize = 2;
    /// The block is 16 `u32` lanes in four words.
    pub const MLANES: usize = 3;
    /// The block is 8 field elements in two words, each its canonical value's
    /// eight big-endian bytes.
    pub const MFELTS: usize = 4;
    pub const BLEN: usize = 5;
    pub const FLAGS: usize = 6;
    /// The chaining value's two words (`h[0..4]`, `h[4..8]`); 0 under `IVF`.
    pub const HADDR0: usize = 7; // ..9
    /// The block's words: four under `MLANES`, the first two under `MFELTS`
    /// (the last two are then 0).
    pub const MADDR0: usize = 9; // ..13
    /// The digest's two words (`out[0..4]`, `out[4..8]`) and their read counts.
    pub const OADDR0: usize = 13; // ..15
    pub const OCNT0: usize = 15; // ..17
    /// The byte-reversed digest's two words and their read counts: 0 on a row
    /// that writes none. Free on the bus (a relabel of the digest's bytes), as
    /// `LFM_BLAKE3`'s `REV_ADDR0`.
    pub const RADDR0: usize = 17; // ..19
    pub const RCNT0: usize = 19; // ..21
    pub const PREP_WIDTH: usize = 21;

    /// Words in a digest (and in a chaining value).
    pub const DIGEST_WORDS: usize = 2;
    /// Words in a block of `u32` lanes.
    pub const LANE_WORDS: usize = 4;
    /// Words in a block of field elements.
    pub const FELT_WORDS: usize = 2;
    /// Standard BLAKE3's rounds, whatever the build's `blake3-6round` says.
    pub const ROUNDS: usize = 7;

    pub const fn haddr(word: usize) -> usize {
        HADDR0 + word
    }
    pub const fn maddr(word: usize) -> usize {
        MADDR0 + word
    }
    pub const fn oaddr(word: usize) -> usize {
        OADDR0 + word
    }
    pub const fn ocnt(word: usize) -> usize {
        OCNT0 + word
    }
    pub const fn raddr(word: usize) -> usize {
        RADDR0 + word
    }
    pub const fn rcnt(word: usize) -> usize {
        RCNT0 + word
    }

    /// The round-chain tag of the compression on head row `row` (0-based):
    /// `row + 1`, so no real compression takes tag 0, which the all-zero
    /// padding rows carry.
    pub const fn tag_for_row(row: usize) -> u64 {
        row as u64 + 1
    }

    /// `B3L_ROUND` — the round rows' instruction group: row `7k + r` is round
    /// `r` of the compression on head row `k`.
    pub mod round {
        pub const MU: usize = 0;
        pub const TAG: usize = 1;
        pub const RND: usize = 2;
        pub const PREP_WIDTH: usize = 3;
    }
}

/// `LFM_LANES` — word ↔ lane conversion (Pack / Unpack). Pack rows receive
/// four lane cells and send the assembled word; Unpack rows receive a word
/// and send its four lanes as base cells. The shared value columns appear in
/// both tuples, which IS the semantics — the chip has no constraints.
pub mod lanes {
    pub const WORD_ADDR: usize = 0;
    pub const LANE_ADDR0: usize = 1; // ..LANE_ADDR3 = 4
    pub const MODE_PACK: usize = 5;
    pub const MODE_UNPACK: usize = 6;
    pub const WORD_MULT: usize = 7; // write-mult of the word (Pack rows only)
    pub const LANE_MULT0: usize = 8; // ..LANE_MULT3 = 11 (Unpack rows only)
    pub const PREP_WIDTH: usize = 12;
}

/// `LFM_HINT` — arena ingestion.
pub mod hint {
    pub const OUT_ADDR: usize = 0;
    pub const MULT: usize = 1;
    pub const PREP_WIDTH: usize = 2;
}

/// `LFM_PUBLIC` — attestation output.
pub mod public {
    pub const IN_ADDR: usize = 0;
    pub const INDEX: usize = 1;
    pub const IS_REAL: usize = 2;
    pub const PREP_WIDTH: usize = 3;
}

/// `LFM_RANGE` — the fixed 2^16 lookup table (program-independent; its group
/// is materialized at commitment time, Milestone B).
pub mod range {
    pub const VALUE: usize = 0;
    pub const PREP_WIDTH: usize = 1;
    pub const NUM_ROWS: usize = 1 << 16;
}

/// Minimum padded height for any instruction column group (the in-tree
/// `.next_power_of_two().max(4)` convention).
pub const MIN_GROUP_ROWS: usize = 4;

/// Pads a real row count to its committed height.
pub fn padded_rows(real_rows: usize) -> usize {
    real_rows.next_power_of_two().max(MIN_GROUP_ROWS)
}
