//! `zkvm_evm_jumpdest_bitmap` on the JUMPDEST-analysis call (ECALL −23), the
//! binding of `syscalls/src/jumpdest.rs` (PR #1040): the same operand rule and
//! the same per-run budget, so a call it makes never stops the VM; operands it
//! does not take are analysed in software. Needs an
//! executor with that call; on one without it the first call stops the VM.

use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const JUMPDEST_SYSCALL_NUMBER: usize = usize::MAX - 22;
/// The longest code one call takes. Must match the executor's.
const MAX_CODE_BYTES: usize = 1 << 17;
/// The bitmap words a run's calls may write. Must match the executor's.
const MAX_ROWS: usize = 128 << 17;

static ROWS_TAKEN: AtomicUsize = AtomicUsize::new(0);

/// The executor's operand rule (`jumpdest::operands_ok`).
fn operands_ok(bitmap: u64, code: u64, len: u64) -> bool {
    const TOP: u64 = 1 << 32;
    let fits = |a: u64, words: u64| a.is_multiple_of(8) && (a & (TOP - 1)) + (8 * words - 1) < TOP;
    (1..=MAX_CODE_BYTES as u64).contains(&len)
        && fits(bitmap, len.div_ceil(64))
        && fits(code, len.div_ceil(8))
}

/// ziskethone's contract (`zkvm_evm.h`): `size.div_ceil(64)` little-endian
/// words to `bitmap`, bit `i % 64` of word `i / 64` set iff `code[i]` is a
/// JUMPDEST outside PUSH data, every bit past `size` zero; `EOK`. `EFAIL`,
/// nothing written, only for `size` 0 or an operand not 8-aligned (the two
/// cases ziskethone's caller checks before it calls; it ignores the status).
/// Operands the call does not take (above 128 KiB, across a `2^32` boundary,
/// or past the run's budget) get the same bitmap from [`software`]. The call
/// reads `code` in whole words, up to `size` rounded up to 8 (the bytes past
/// `size` are ignored).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_evm_jumpdest_bitmap(
    code: *const u8,
    size: usize,
    bitmap: *mut u64,
) -> i32 {
    if size == 0 || !(code as u64 | bitmap as u64).is_multiple_of(8) {
        return super::EFAIL;
    }
    let taken = ROWS_TAKEN.load(Relaxed) + size.div_ceil(64);
    if !operands_ok(bitmap as u64, code as u64, size as u64) || taken > MAX_ROWS {
        unsafe {
            software(
                core::slice::from_raw_parts(code, size),
                core::slice::from_raw_parts_mut(bitmap, size.div_ceil(64)),
            )
        };
        return super::EOK;
    }
    ROWS_TAKEN.store(taken, Relaxed);
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") bitmap,
            in("a1") code,
            in("a2") size,
            in("a7") JUMPDEST_SYSCALL_NUMBER,
            options(nostack, preserves_flags),
        )
    }
    super::EOK
}

/// The bitmap of `code` into `bitmap` (`code.len().div_ceil(64)` words), in
/// software: PUSH1..PUSH32 skip their data, a PUSH cut by the end included.
fn software(code: &[u8], bitmap: &mut [u64]) {
    bitmap.fill(0);
    let mut i = 0;
    while i < code.len() {
        let op = code[i];
        if op == 0x5b {
            bitmap[i / 64] |= 1 << (i % 64);
        } else if (0x60..=0x7f).contains(&op) {
            i += usize::from(op - 0x5f);
        }
        i += 1;
    }
}
