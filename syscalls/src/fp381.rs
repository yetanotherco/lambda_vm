//! The BLS12-381 field calls (`ECALL −19` and `−20`): one multiply, add or
//! subtract in the curve's base field `Fp`, or in `Fp2 = Fp[u]/(u² + 1)`,
//! proven by the FP381 and FP2_381 tables.
//!
//! An `Fp` value is a `[u64; 6]`, the integer's 64-bit limbs least
//! significant first (no Montgomery form); an `Fp2` value `c0 + c1·u` is
//! `[c0, c1]`. Operands may be any 384-bit integers; the result is the one
//! residue below the modulus. The result's place and the two operands may
//! alias in any way.
//!
//! What a call needs, or the VM stops (the executor refuses it): each
//! operand's bytes below one `2^32` boundary of its low address word
//! ([`within_one_window`]), and an operation of 0, 1 or 2. The types keep
//! every operand 8-aligned.

/// The `Fp` call's number in `a7`: `−19`. Must match the executor's
/// `FP381_SYSCALL_NUMBER`.
pub const FP381_SYSCALL_NUMBER: usize = usize::MAX - 18;
/// The `Fp2` call's number in `a7`: `−20`. Must match the executor's
/// `FP2_381_SYSCALL_NUMBER`.
pub const FP2_381_SYSCALL_NUMBER: usize = usize::MAX - 19;

/// An element of the base field: six little-endian limbs.
pub type Fp = [u64; 6];
/// An element `c0 + c1·u` of the quadratic extension: `[c0, c1]`.
pub type Fp2 = [Fp; 2];

/// The operations, as `a3` names them.
pub const OP_MUL: u64 = 0;
pub const OP_ADD: u64 = 1;
pub const OP_SUB: u64 = 2;

/// Whether the `len` bytes at `address` stay below one `2^32` boundary of the
/// address's low word: the calls take an operand only there.
#[inline(always)]
pub fn within_one_window(address: u64, len: u64) -> bool {
    const TOP: u64 = 1 << 32;
    len <= TOP && (address & (TOP - 1)) + len <= TOP
}

/// `*dst = x op y` in the base field.
///
/// # Safety
/// `x` and `y` point to readable values and `dst` to a writable one, each
/// within one `2^32` window of its low address word; `op` is 0, 1 or 2.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn fp_raw(dst: *mut Fp, x: *const Fp, y: *const Fp, op: u64) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") dst, // x10 = the result's address
            in("a1") x,   // x11 = X's address
            in("a2") y,   // x12 = Y's address
            in("a3") op,  // x13 = the operation
            in("a7") FP381_SYSCALL_NUMBER,
            options(nostack, preserves_flags),
        )
    }
}

/// `*dst = x op y` in the quadratic extension.
///
/// # Safety
/// As [`fp_raw`].
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn fp2_raw(dst: *mut Fp2, x: *const Fp2, y: *const Fp2, op: u64) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") dst,
            in("a1") x,
            in("a2") y,
            in("a3") op,
            in("a7") FP2_381_SYSCALL_NUMBER,
            options(nostack, preserves_flags),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_numbers_are_minus_19_and_20() {
        assert_eq!(FP381_SYSCALL_NUMBER as u64, (-19i64) as u64);
        assert_eq!(FP2_381_SYSCALL_NUMBER as u64, (-20i64) as u64);
    }

    #[test]
    fn a_window_is_two_to_the_32() {
        assert!(within_one_window(0, 48));
        assert!(within_one_window((1 << 32) - 48, 48));
        assert!(!within_one_window((1 << 32) - 40, 48));
        assert!(within_one_window(u64::MAX - 95, 96));
        assert!(!within_one_window(u64::MAX - 94, 96));
        assert!(within_one_window(7 << 32, 1 << 20));
    }
}
