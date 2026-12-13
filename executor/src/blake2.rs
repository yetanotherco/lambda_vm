//! The BLAKE2b compression call: EIP-152's `F` (precompile 0x09) on one
//! block of guest memory.
//!
//! ## The call
//!
//! `ECALL` with `a7` = [`BLAKE2B_SYSCALL_NUMBER`] (`−6`) and `a0` (x10) the
//! address of one 8-aligned block of [`BLOCK_WORDS`] little-endian 64-bit
//! words ([`BLOCK_BYTES`] bytes):
//!
//! | words | content |
//! |---|---|
//! | 0..7 | `h`, replaced by the result |
//! | 8..23 | `m` |
//! | 24, 25 | `t0`, `t1` |
//! | 26 | low 32 bits: the rounds; high 32 bits: `f` (0 or 1) |
//!
//! Words 8..26 are read at the call's timestamp `T` and words 0..7 replaced at
//! `T + 1`. The call changes no register.
//!
//! ## What the executor refuses
//!
//! A call the tables cannot lay out stops the VM with [`Blake2Refusal`]
//! before anything is written:
//! - a pointer that is not 8-aligned, or a block whose bytes cross a `2^32`
//!   boundary of its low address word (the word memory's rule);
//! - an `f` word above 1;
//! - a call that takes the run past what a block's tables hold
//!   ([`MAX_CALLS`] calls, [`MAX_ROUNDS`] rounds: [`Blake2Budget`]).
//!
//! The guest's wrapper builds the block in its own aligned buffer, so a valid
//! EVM call is refused only by the budget.

use crate::vm::memory::GuestMemory;

/// The call's number in `a7`: `−6` as a 64-bit two's complement.
pub const BLAKE2B_SYSCALL_NUMBER: u64 = u64::MAX - 5;

/// Words of the call's block: `h` (8), `m` (16), `t` (2), rounds and `f` (1).
pub const BLOCK_WORDS: usize = 27;
/// Bytes of the call's block.
pub const BLOCK_BYTES: u64 = 8 * BLOCK_WORDS as u64;
/// Word index of `m`'s first word, of `t0`, and of the rounds-and-flag word.
pub const M_WORD: usize = 8;
pub const T_WORD: usize = 24;
pub const RF_WORD: usize = 26;

/// The calls and rounds a run may take: what a block's tables hold (BLAKE2B:
/// 64 tables of `2^16` rows; BLAKE2B_ROUND: 1,024 tables of `2^18` rows).
pub const MAX_CALLS: u64 = 64 << 16;
pub const MAX_ROUNDS: u64 = 1024 << 18;

/// BLAKE2b's initialisation vector (RFC 7693, appendix C.2).
pub const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// The message schedule: round `r` takes row `r mod 10` (RFC 7693, 2.7).
pub const SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

/// The eight G functions of a round, `(a, b, c, d)`: four on the columns, then
/// four on the diagonals. G number `g` takes the message words
/// `SIGMA[r][2g]` and `SIGMA[r][2g + 1]`.
pub const LANES: [[usize; 4]; 8] = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 5, 10, 15],
    [1, 6, 11, 12],
    [2, 7, 8, 13],
    [3, 4, 9, 14],
];

/// The G function on `(a, b, c, d)` with message words `x`, `y`.
#[inline(always)]
pub fn g(v: &mut [u64; 16], [a, b, c, d]: [usize; 4], x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

/// One round on the work vector with SIGMA row `sigma_row` (`< 10`).
#[inline(always)]
pub fn round(v: &mut [u64; 16], m: &[u64; 16], sigma_row: usize) {
    let s = &SIGMA[sigma_row];
    for (i, lane) in LANES.iter().enumerate() {
        g(v, *lane, m[s[2 * i]], m[s[2 * i + 1]]);
    }
}

/// The work vector before round 0: `h`, `IV[0..4]`, `IV[4..6]` xor `t`,
/// `IV[6]` inverted when `f`, `IV[7]`.
pub fn init(h: &[u64; 8], t: [u64; 2], f: bool) -> [u64; 16] {
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);
    v[12] ^= t[0];
    v[13] ^= t[1];
    if f {
        v[14] = !v[14];
    }
    v
}

/// The feed-forward: `h xor v[0..8] xor v[8..16]`.
pub fn finish(h: &[u64; 8], v: &[u64; 16]) -> [u64; 8] {
    std::array::from_fn(|i| h[i] ^ v[i] ^ v[i + 8])
}

/// `count` rounds from the work vector `v`, the first of them round index
/// `first_index` (its SIGMA row `first_index mod 10`).
pub fn rounds_from(mut v: [u64; 16], m: &[u64; 16], first_index: u64, count: u64) -> [u64; 16] {
    let mut row = (first_index % 10) as usize;
    for _ in 0..count {
        round(&mut v, m, row);
        row = if row == 9 { 0 } else { row + 1 };
    }
    v
}

/// EIP-152's `F`: `h` replaced by the compression of `m` with counter `t`,
/// final-block flag `f`, over `rounds` rounds.
pub fn compress(rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: [u64; 2], f: bool) {
    let v = rounds_from(init(h, t, f), m, 0, u64::from(rounds));
    *h = finish(h, &v);
}

/// One call's operands, as its block holds them before the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub h: [u64; 8],
    pub m: [u64; 16],
    pub t: [u64; 2],
    pub rounds: u32,
    /// The high half of word 26: 0 or 1 in a call the executor runs.
    pub f: u32,
}

impl Block {
    /// The operands from the block's 27 words.
    pub fn from_words(w: &[u64; BLOCK_WORDS]) -> Self {
        Self {
            h: std::array::from_fn(|i| w[i]),
            m: std::array::from_fn(|i| w[M_WORD + i]),
            t: [w[T_WORD], w[T_WORD + 1]],
            rounds: w[RF_WORD] as u32,
            f: (w[RF_WORD] >> 32) as u32,
        }
    }

    /// The block's 27 words.
    pub fn words(&self) -> [u64; BLOCK_WORDS] {
        let mut w = [0u64; BLOCK_WORDS];
        w[..8].copy_from_slice(&self.h);
        w[M_WORD..M_WORD + 16].copy_from_slice(&self.m);
        w[T_WORD..T_WORD + 2].copy_from_slice(&self.t);
        w[RF_WORD] = u64::from(self.rounds) | (u64::from(self.f) << 32);
        w
    }

    /// The work vector before round 0. `f` must be 0 or 1.
    pub fn v0(&self) -> [u64; 16] {
        init(&self.h, self.t, self.f == 1)
    }

    /// The new `h`: the compression of this block.
    pub fn result(&self) -> [u64; 8] {
        let v = rounds_from(self.v0(), &self.m, 0, u64::from(self.rounds));
        finish(&self.h, &v)
    }
}

/// Why the executor refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Blake2Refusal {
    #[error("blake2b call: the block at {0:#x} is not 8-aligned")]
    Misaligned(u64),
    #[error("blake2b call: the block at {0:#x} crosses a 2^32 boundary of its low address word")]
    CrossesBoundary(u64),
    #[error("blake2b call: a final-block flag of {0}; a call takes 0 or 1")]
    Flag(u32),
    #[error(
        "blake2b call: the run's {calls} calls and {rounds} rounds would pass a block's \
         {max_calls} and {max_rounds} (its BLAKE2B and BLAKE2B_ROUND tables)"
    )]
    OverBudget {
        calls: u64,
        rounds: u64,
        max_calls: u64,
        max_rounds: u64,
    },
}

/// The address rule: the block 8-aligned and its 216 bytes below one `2^32`
/// boundary of its low address word.
pub fn pointer_ok(ptr: u64) -> Result<(), Blake2Refusal> {
    const TOP: u64 = 1 << 32;
    if !ptr.is_multiple_of(8) {
        return Err(Blake2Refusal::Misaligned(ptr));
    }
    if (ptr % TOP) + (BLOCK_BYTES - 1) >= TOP {
        return Err(Blake2Refusal::CrossesBoundary(ptr));
    }
    Ok(())
}

/// The block's 27 words at `ptr`, which [`pointer_ok`] admits.
fn read_block<M: GuestMemory>(memory: &M, ptr: u64) -> [u64; BLOCK_WORDS] {
    let mut bytes = [0u8; BLOCK_BYTES as usize];
    memory.read_range(ptr, &mut bytes);
    std::array::from_fn(|i| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().expect("8")))
}

/// A run's calls and rounds so far, against their caps (a block's,
/// [`MAX_CALLS`] and [`MAX_ROUNDS`], unless a test or a direct VM program sets
/// others). Each engine takes a call into it before the call runs
/// ([`Blake2Budget::take`]), so a run over the caps stops at the call that
/// crosses them, nothing of it read or written and none of its rounds run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blake2Budget {
    calls: u64,
    rounds: u64,
    max_calls: u64,
    max_rounds: u64,
}

impl Default for Blake2Budget {
    fn default() -> Self {
        Self::with_caps(MAX_CALLS, MAX_ROUNDS)
    }
}

impl Blake2Budget {
    /// Nothing taken yet, under these caps.
    pub const fn with_caps(max_calls: u64, max_rounds: u64) -> Self {
        Self {
            calls: 0,
            rounds: 0,
            max_calls,
            max_rounds,
        }
    }

    /// No cap: for a replay of cycles a run has already taken.
    pub const fn unlimited() -> Self {
        Self::with_caps(u64::MAX, u64::MAX)
    }

    /// The calls and rounds taken so far.
    pub const fn taken(&self) -> (u64, u64) {
        (self.calls, self.rounds)
    }

    /// These counts as taken so far (a budget moved under new caps).
    pub fn restore(&mut self, calls: u64, rounds: u64) {
        (self.calls, self.rounds) = (calls, rounds);
    }

    /// Takes the call at hand (its block at `ptr`) into the count before it
    /// runs. Refused, nothing counted, when either count would pass its cap.
    /// A call the executor refuses for its pointer or flag is not counted: it
    /// stops the run itself.
    pub fn take<M: GuestMemory>(&mut self, memory: &M, ptr: u64) -> Result<(), Blake2Refusal> {
        if pointer_ok(ptr).is_err() {
            return Ok(());
        }
        let Some(word) = memory.load_doubleword(ptr + 8 * RF_WORD as u64).ok() else {
            return Ok(());
        };
        if word >> 32 > 1 {
            return Ok(());
        }
        let calls = self.calls + 1;
        let rounds = self.rounds.saturating_add(word & 0xffff_ffff);
        if calls > self.max_calls || rounds > self.max_rounds {
            return Err(Blake2Refusal::OverBudget {
                calls,
                rounds,
                max_calls: self.max_calls,
                max_rounds: self.max_rounds,
            });
        }
        (self.calls, self.rounds) = (calls, rounds);
        Ok(())
    }
}

/// The call on guest memory: the block at `ptr` read whole, `h` (words 0..7)
/// replaced by its compression. Nothing is written on a refusal.
pub fn run_call<M: GuestMemory>(memory: &mut M, ptr: u64) -> Result<(), Blake2Refusal> {
    pointer_ok(ptr)?;
    let block = Block::from_words(&read_block(memory, ptr));
    if block.f > 1 {
        return Err(Blake2Refusal::Flag(block.f));
    }
    let out = block.result();
    let mut bytes = [0u8; 64];
    for (chunk, word) in bytes.chunks_exact_mut(8).zip(out) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    memory.write_range(ptr, &bytes);
    Ok(())
}
