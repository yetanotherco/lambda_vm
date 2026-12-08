//! The JUMPDEST-analysis call (`ECALL −23`): the bitmap of an EVM code's valid
//! jump destinations, proven by the JUMPDEST table and its fixed step table.
//!
//! `a0` is the bitmap's first 64-bit word, `a1` code byte 0, `a2` the code's
//! length `n`. The call reads the code's `n.div_ceil(8)` whole words (the bytes
//! of the last one past `n` may hold anything) and writes `n.div_ceil(64)`
//! bitmap words: bit `i % 64` of word `i / 64` is set exactly when byte `i` is
//! a JUMPDEST opcode (PUSH1..PUSH32 data skipped, a PUSH cut by the end of the
//! code included), every bit past `n` zero. The code is read before the bitmap
//! is written, so the two may overlap.
//!
//! What a call needs, or the VM stops (the executor refuses it): `n` from 1 to
//! [`MAX_CODE_BYTES`]; each operand 8-aligned and its whole words below one
//! `2^32` boundary of its low address word; and the run's calls within what a
//! block's tables hold ([`MAX_ROWS`] bitmap words). [`jump_dests`] checks all
//! three and answers false for a code it does not hand over, which the caller
//! then analyses in software.

use core::mem::MaybeUninit;

/// The call's number in `a7`: `−23`. Must match the executor's
/// `JUMPDEST_SYSCALL_NUMBER`.
pub const JUMPDEST_SYSCALL_NUMBER: usize = usize::MAX - 22;

/// The longest code one call takes. Must match the executor's.
pub const MAX_CODE_BYTES: usize = 1 << 17;

/// The bitmap words a run's calls may write. Must match the executor's
/// `MAX_ROWS`.
pub const MAX_ROWS: usize = 128 << 17;

/// Whether the VM serves a call with the bitmap at `bitmap`, the code at
/// `code` and `len` bytes: the executor's own rule (`jumpdest::operands_ok`),
/// so a caller that checks this first never stops the VM on it.
pub fn operands_ok(bitmap: u64, code: u64, len: u64) -> bool {
    const TOP: u64 = 1 << 32;
    let fits = |a: u64, words: u64| a.is_multiple_of(8) && (a & (TOP - 1)) + (8 * words - 1) < TOP;
    (1..=MAX_CODE_BYTES as u64).contains(&len)
        && fits(bitmap, len.div_ceil(64))
        && fits(code, len.div_ceil(8))
}

/// The raw call: the bitmap of the `len` code bytes at `code` written at
/// `bitmap`.
///
/// # Safety
/// `code` points to `len.div_ceil(8)` readable words and `bitmap` to
/// `len.div_ceil(64)` writable ones; [`operands_ok`] holds, and the run's
/// calls stay within [`MAX_ROWS`] words, or the VM stops.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn jump_dests_raw(bitmap: *mut u64, code: *const u8, len: usize) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") bitmap,
            in("a1") code,
            in("a2") len,
            in("a7") JUMPDEST_SYSCALL_NUMBER,
            options(nostack, preserves_flags),
        )
    }
}

/// The bitmap words the calls of this run have taken, against [`MAX_ROWS`].
#[cfg(target_arch = "riscv64")]
static ROWS_TAKEN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// The bitmap of the first `len` bytes of `code` into `bitmap`, in one call,
/// when the call takes them: true then (and for `len = 0`, which makes no
/// call). False, nothing written, when it does not: `code` shorter than `len`
/// rounded up to whole words, `bitmap` shorter than `len.div_ceil(64)` words,
/// [`operands_ok`] refused, the run's calls at [`MAX_ROWS`] words, or off the
/// guest. The caller then analyses the code itself.
pub fn jump_dests(code: &[u8], len: usize, bitmap: &mut [u64]) -> bool {
    // SAFETY: MaybeUninit<u64> has the same size and alignment as u64, and
    // jump_dests_uninit only writes initialized u64 values to this slice.
    let bitmap =
        unsafe { core::slice::from_raw_parts_mut(bitmap.as_mut_ptr().cast(), bitmap.len()) };
    jump_dests_uninit(code, len, bitmap)
}

/// Like [`jump_dests`], but the bitmap may be uninitialized. On success every
/// required bitmap word (the first `len.div_ceil(64)` words) is written. On
/// refusal no words are written.
pub fn jump_dests_uninit(code: &[u8], len: usize, bitmap: &mut [MaybeUninit<u64>]) -> bool {
    if len == 0 {
        return true;
    }
    let words = len.div_ceil(64);
    if code.len() < len.next_multiple_of(8)
        || bitmap.len() < words
        || !operands_ok(bitmap.as_ptr() as u64, code.as_ptr() as u64, len as u64)
    {
        return false;
    }
    #[cfg(target_arch = "riscv64")]
    {
        use core::sync::atomic::Ordering::Relaxed;
        let taken = ROWS_TAKEN.load(Relaxed) + words;
        if taken > MAX_ROWS {
            return false;
        }
        ROWS_TAKEN.store(taken, Relaxed);
        // SAFETY: `code` holds `len` rounded up to whole words and `bitmap`
        // `len.div_ceil(64)` words, both live borrows; the rule and the run's
        // budget were checked above.
        unsafe { jump_dests_raw(bitmap.as_mut_ptr().cast(), code.as_ptr(), len) };
        true
    }
    #[cfg(not(target_arch = "riscv64"))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_number_is_minus_23() {
        assert_eq!(JUMPDEST_SYSCALL_NUMBER as u64, (-23i64) as u64);
    }

    #[test]
    fn the_operand_rule_takes_exactly_the_whole_words_below_one_boundary() {
        const TOP: u64 = 1 << 32;
        assert!(operands_ok(0x1000, 0x2000, 1));
        assert!(operands_ok(0x1000, 0x2000, MAX_CODE_BYTES as u64));
        assert!(!operands_ok(0x1000, 0x2000, 0));
        assert!(!operands_ok(0x1000, 0x2000, MAX_CODE_BYTES as u64 + 1));
        assert!(!operands_ok(0x1004, 0x2000, 8));
        assert!(!operands_ok(0x1000, 0x2004, 8));
        // 65 bytes: nine code words, two bitmap words, each ending on 2^32 - 1.
        assert!(operands_ok(TOP - 16, TOP - 72, 65));
        assert!(!operands_ok(TOP - 8, TOP - 72, 65));
        assert!(!operands_ok(TOP - 16, TOP - 64, 65));
    }
}
