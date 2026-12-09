//! The JUMPDEST-analysis call: the bitmap of an EVM code's valid jump
//! destinations, one bit a code byte.
//!
//! ## The call
//!
//! `ECALL` with `a7` = [`JUMPDEST_SYSCALL_NUMBER`] (`−23`):
//! - `a0` (x10): the address of the bitmap's first 64-bit word;
//! - `a1` (x11): the address of code byte 0;
//! - `a2` (x12): the code's length `n` in bytes, `1 ..= MAX_CODE_BYTES`.
//!
//! The call reads the [`source_words`]`(n)` aligned words from `a1` (the bytes
//! of the last word past `n` may hold anything) and writes the
//! [`bitmap_words`]`(n)` words from `a0`: bit `i % 64` of word `i / 64` is set
//! exactly when `i < n` and byte `i` is an opcode `0x5b` (JUMPDEST). An opcode
//! `0x60 ..= 0x7f` (PUSH1 ..= PUSH32) makes its next `op − 0x5f` bytes data,
//! which a PUSH cut by the end of the code leaves past it; every other byte,
//! PUSH0 included, is one opcode. Every bit past `n` is zero. The code is read
//! at the call's timestamp `T` and the bitmap written at `T + 1`, so the two
//! may overlap: the bitmap is the code's as it was before the call. It changes
//! no register.
//!
//! ## What the executor refuses
//!
//! A call the tables cannot lay out stops the VM with [`JumpdestRefusal`]
//! before anything is written:
//! - a length of 0 or above [`MAX_CODE_BYTES`];
//! - an address that is not 8-aligned, or an operand whose bytes cross a
//!   `2^32` boundary of its low address word (the word memory's rule);
//! - a call that takes the run past what a block's tables hold
//!   ([`MAX_ROWS`] rows, [`JumpdestBudget`]).
//!
//! The guest's wrapper checks the first two before it calls and analyses a
//! code it cannot hand over in software.

use crate::vm::memory::GuestMemory;

/// The call's number in `a7`: `−23` as a 64-bit two's complement.
pub const JUMPDEST_SYSCALL_NUMBER: u64 = u64::MAX - 22;

/// The longest code one call analyses: `2^17` bytes. The table's remaining
/// count is a 16-bit limb and a bit.
pub const MAX_CODE_BYTES: u64 = 1 << 17;

/// Code bytes a table row analyses: one bitmap word.
pub const BYTES_PER_ROW: u64 = 64;

/// The rows a run's calls may take: what a block's JUMPDEST tables hold (128
/// tables of `2^17` rows, the prover's caps for its JUMPDEST kind).
pub const MAX_ROWS: u64 = 128 << 17;

/// The highest pending-PUSH count a state carries: PUSH32's.
pub const MAX_PUSH: u8 = 32;

/// The opcode that marks a valid jump destination.
pub const JUMPDEST: u8 = 0x5b;

/// Rows (bitmap words) a call of `n` code bytes takes.
pub const fn bitmap_words(n: u64) -> u64 {
    n.div_ceil(BYTES_PER_ROW)
}

/// Aligned source words a call of `n` code bytes reads.
pub const fn source_words(n: u64) -> u64 {
    n.div_ceil(8)
}

/// One byte of the walk, as the fixed table states it: from `state` pending
/// PUSH data bytes, byte `byte` leads to the next state and sets a bit or not.
/// A data byte (`state > 0`) is never a destination; an opcode `0x60 ..= 0x7f`
/// makes its `op − 0x5f` data bytes pending.
pub const fn step(state: u8, byte: u8) -> (u8, bool) {
    if state > 0 {
        (state - 1, false)
    } else if byte >= 0x60 && byte <= 0x7f {
        (byte - 0x5f, false)
    } else {
        (0, byte == JUMPDEST)
    }
}

/// The bitmap of `code`, [`bitmap_words`] long: the PC walk EVM
/// implementations run (an opcode at a time, a PUSH skipping its data).
pub fn analyze(code: &[u8]) -> Vec<u64> {
    let mut bitmap = vec![0u64; code.len().div_ceil(BYTES_PER_ROW as usize)];
    let mut pc = 0;
    while pc < code.len() {
        let op = code[pc];
        if op == JUMPDEST {
            bitmap[pc / 64] |= 1 << (pc % 64);
        }
        pc += if (0x60..=0x7f).contains(&op) {
            usize::from(op - 0x5e)
        } else {
            1
        };
    }
    bitmap
}

/// Why the executor refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum JumpdestRefusal {
    #[error("jumpdest call: a code of {0} bytes; a call takes 1 to {MAX_CODE_BYTES}")]
    Length(u64),
    #[error("jumpdest call: the operand at {0:#x} is not 8-aligned")]
    Misaligned(u64),
    #[error("jumpdest call: the operand at {0:#x} crosses a 2^32 boundary of its low address word")]
    CrossesBoundary(u64),
    #[error(
        "jumpdest call: the run's {rows} rows would pass a block's {max_rows} (its JUMPDEST tables)"
    )]
    OverBudget { rows: u64, max_rows: u64 },
}

/// The address and length rule, `[bitmap, code]` and the length: the length
/// `1 ..= MAX_CODE_BYTES`, each operand 8-aligned and its bytes (the whole
/// words the call reads or writes) below one `2^32` boundary of its low
/// address word.
pub fn operands_ok(bitmap: u64, code: u64, n: u64) -> Result<(), JumpdestRefusal> {
    const TOP: u64 = 1 << 32;
    if n == 0 || n > MAX_CODE_BYTES {
        return Err(JumpdestRefusal::Length(n));
    }
    for (a, words) in [(bitmap, bitmap_words(n)), (code, source_words(n))] {
        if !a.is_multiple_of(8) {
            return Err(JumpdestRefusal::Misaligned(a));
        }
        if (a % TOP) + (8 * words - 1) >= TOP {
            return Err(JumpdestRefusal::CrossesBoundary(a));
        }
    }
    Ok(())
}

/// A run's JUMPDEST rows so far, against its cap (a block's, [`MAX_ROWS`],
/// unless a test or a direct VM program sets another). Each engine takes a
/// call into it before the call runs ([`JumpdestBudget::take`]), so a run
/// over the cap stops at the call that crosses it, nothing of it read or
/// written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpdestBudget {
    rows: u64,
    max_rows: u64,
}

impl Default for JumpdestBudget {
    fn default() -> Self {
        Self::with_cap(MAX_ROWS)
    }
}

impl JumpdestBudget {
    /// No row yet, under this cap.
    pub const fn with_cap(max_rows: u64) -> Self {
        Self { rows: 0, max_rows }
    }

    /// No cap: for a replay of cycles a run has already taken.
    pub const fn unlimited() -> Self {
        Self::with_cap(u64::MAX)
    }

    /// The rows taken so far.
    pub const fn taken(&self) -> u64 {
        self.rows
    }

    /// The rows taken so far set to `rows` (a budget moved under a new cap).
    pub fn restore(&mut self, rows: u64) {
        self.rows = rows;
    }

    /// Takes a call of `n` code bytes into the count before it runs. Refused,
    /// nothing counted, when the count would pass its cap. A length the call
    /// refuses is not counted: the call stops the run itself.
    pub fn take(&mut self, n: u64) -> Result<(), JumpdestRefusal> {
        if n == 0 || n > MAX_CODE_BYTES {
            return Ok(());
        }
        let rows = self.rows + bitmap_words(n);
        if rows > self.max_rows {
            return Err(JumpdestRefusal::OverBudget {
                rows,
                max_rows: self.max_rows,
            });
        }
        self.rows = rows;
        Ok(())
    }
}

/// The call on guest memory: the bitmap of the `n` code bytes at `code`
/// written at `bitmap`. Every source word is read before any bitmap word is
/// written; nothing is written on a refusal.
pub fn run_call<M: GuestMemory>(
    memory: &mut M,
    bitmap: u64,
    code: u64,
    n: u64,
) -> Result<(), JumpdestRefusal> {
    operands_ok(bitmap, code, n)?;
    // In range and below one 2^32 boundary of each operand's low word, so
    // neither range wraps.
    let mut bytes = vec![0u8; 8 * source_words(n) as usize];
    memory.read_range(code, &mut bytes);
    let words = analyze(&bytes[..n as usize]);
    let out: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    memory.write_range(bitmap, &out);
    Ok(())
}
