//! The 256-bit modular arithmetic call (`ECALL −13`): one multiply, add or
//! subtract of 256-bit values modulo a 256-bit modulus, proven by the ARITH256
//! table.
//!
//! Each value is a `[u64; 4]`, its 64-bit limbs least significant first (a
//! `U256`'s own layout), so every operand is 8-aligned by its type. The result
//! is written over the first operand. The operands may alias one another.
//!
//! What a call needs, or the VM stops (the executor refuses it; the caller
//! checks first):
//! - each operand's 32 bytes below one `2^32` boundary of its low address word
//!   ([`fits`]);
//! - the modulus nonzero;
//! - a multiply: `x < m` or `y < m` (then the quotient fits the table);
//! - a subtract: `y ≤ x + m` (`y < m` or `y ≤ x` suffices).
//!
//! An add has no other condition: [`reduce`] (`x + 0`) brings any `x` below
//! `m`.

/// The call's number in `a7` (`−13`). Must match the executor's
/// `executor::arith::ARITH256_SYSCALL_NUMBER`.
pub const ARITH256_SYSCALL_NUMBER: usize = usize::MAX - 12;

/// A 256-bit value: four little-endian 64-bit limbs.
pub type U256 = [u64; 4];

/// The wide multiply-add call's number in `a7` (`−14`): `c, e = x·y + c + e`
/// split at `2^256` (low half into `c`, high half into `e`). Must match the
/// executor's `executor::arith::ARITH256_WIDE_SYSCALL_NUMBER`.
pub const ARITH256_WIDE_SYSCALL_NUMBER: usize = usize::MAX - 13;

/// The divide call's number in `a7` (`−15`): `(hi, lo) = (Q, D)` of
/// `(hi·2^256 + lo) / m`. Must match the executor's
/// `executor::arith::ARITH256_DIV_SYSCALL_NUMBER`.
pub const ARITH256_DIV_SYSCALL_NUMBER: usize = usize::MAX - 14;

/// The operation register `a3`: `x·y mod m`.
pub const OP_MUL: u64 = 0;
/// `(x + y) mod m`.
pub const OP_ADD: u64 = 1;
/// `(x − y) mod m`.
pub const OP_SUB: u64 = 2;

/// Whether the call takes operands at these addresses: each one's 32 bytes
/// below one `2^32` boundary of its low address word (the executor's address
/// rule; alignment holds by type).
#[inline(always)]
pub fn addresses_ok(addresses: [u64; 3]) -> bool {
    const TOP: u64 = 1 << 32;
    addresses.iter().all(|&a| (a & (TOP - 1)) + 31 < TOP)
}

/// [`addresses_ok`] for three operands.
#[inline(always)]
pub fn fits(x: &U256, y: &U256, m: &U256) -> bool {
    addresses_ok([x.as_ptr() as u64, y.as_ptr() as u64, m.as_ptr() as u64])
}

/// The call on raw operand addresses.
///
/// # Safety
///
/// `x`, `y` and `m` point at live `U256`s (any of them may be the same), `x`
/// writable; the operands meet the call's conditions (module docs).
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn arith256_raw(x: *mut U256, y: *const U256, m: *const U256, op: u64) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") x,  // x10 = X's address, replaced by the result
            in("a1") y,  // x11 = Y's address
            in("a2") m,  // x12 = the modulus's address
            in("a3") op, // x13 = the operation
            in("a7") ARITH256_SYSCALL_NUMBER,
        )
    }
}

/// The call on raw operand addresses (riscv64 guests only).
///
/// # Safety
///
/// See the riscv64 version.
#[cfg(not(target_arch = "riscv64"))]
pub unsafe fn arith256_raw(_x: *mut U256, _y: *const U256, _m: *const U256, _op: u64) {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

/// `x = x·y mod m`. Needs `m ≠ 0` and `x < m` or `y < m`.
#[inline(always)]
pub fn mulmod(x: &mut U256, y: &U256, m: &U256) {
    unsafe { arith256_raw(x, y, m, OP_MUL) }
}

/// `x = x² mod m`. Needs `m ≠ 0` and `x < m`.
#[inline(always)]
pub fn sqrmod(x: &mut U256, m: &U256) {
    let p: *mut U256 = x;
    unsafe { arith256_raw(p, p, m, OP_MUL) }
}

/// `x = (x + y) mod m`. Needs `m ≠ 0`.
#[inline(always)]
pub fn addmod(x: &mut U256, y: &U256, m: &U256) {
    unsafe { arith256_raw(x, y, m, OP_ADD) }
}

/// `x = (x − y) mod m`. Needs `m ≠ 0` and `y ≤ x + m`.
#[inline(always)]
pub fn submod(x: &mut U256, y: &U256, m: &U256) {
    unsafe { arith256_raw(x, y, m, OP_SUB) }
}

/// `x = x mod m` (`x + 0`). Needs `m ≠ 0`.
#[inline(always)]
pub fn reduce(x: &mut U256, m: &U256) {
    const ZERO: U256 = [0; 4];
    unsafe { arith256_raw(x, &ZERO, m, OP_ADD) }
}

/// The wide call on raw addresses: `c` and `e` replaced by the low and high
/// halves of `x·y + c + e`.
///
/// # Safety
///
/// Live operands; `c` and `e` writable and not overlapping; every address
/// fits ([`addresses_ok`]). `x` and `y` may alias anything.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn muladd_raw(c: *mut U256, e: *mut U256, x: *const U256, y: *const U256) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") c, // x10 = C's address, replaced by the low half
            in("a1") e, // x11 = E's address, replaced by the high half
            in("a2") x, // x12 = X's address
            in("a3") y, // x13 = Y's address
            in("a7") ARITH256_WIDE_SYSCALL_NUMBER,
        )
    }
}

/// The wide call on raw addresses (riscv64 guests only).
///
/// # Safety
///
/// See the riscv64 version.
#[cfg(not(target_arch = "riscv64"))]
pub unsafe fn muladd_raw(_c: *mut U256, _e: *mut U256, _x: *const U256, _y: *const U256) {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

/// `(c, e) = (low, high)` halves of `x·y + c + e`. The borrows keep `c` and
/// `e` apart; every address must fit ([`addresses_ok`]).
#[inline(always)]
pub fn muladd(c: &mut U256, e: &mut U256, x: &U256, y: &U256) {
    unsafe { muladd_raw(c, e, x, y) }
}

/// The divide call on raw addresses: `hi` replaced by the quotient, `lo`
/// by the remainder of `(hi·2^256 + lo) / m`.
///
/// # Safety
///
/// Live operands; `hi` and `lo` writable and not overlapping; `m ≠ 0`,
/// `hi < m`; every address fits ([`addresses_ok`]). `m` may alias either.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn div_raw(hi: *mut U256, lo: *mut U256, m: *const U256) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") hi, // x10 = N_hi's address, replaced by the quotient
            in("a1") lo, // x11 = N_lo's address, replaced by the remainder
            in("a2") m,  // x12 = the divisor's address
            in("a7") ARITH256_DIV_SYSCALL_NUMBER,
        )
    }
}

/// The divide call on raw addresses (riscv64 guests only).
///
/// # Safety
///
/// See the riscv64 version.
#[cfg(not(target_arch = "riscv64"))]
pub unsafe fn div_raw(_hi: *mut U256, _lo: *mut U256, _m: *const U256) {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

/// `(hi, lo) = (Q, D)` of `(hi·2^256 + lo) / m`. Needs `m ≠ 0`, `hi < m`, and
/// every address to fit ([`addresses_ok`]).
#[inline(always)]
pub fn div(hi: &mut U256, lo: &mut U256, m: &U256) {
    unsafe { div_raw(hi, lo, m) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_numbers_are_minus_13_to_15() {
        assert_eq!(ARITH256_SYSCALL_NUMBER as u64, (-13i64) as u64);
        assert_eq!(ARITH256_WIDE_SYSCALL_NUMBER as u64, (-14i64) as u64);
        assert_eq!(ARITH256_DIV_SYSCALL_NUMBER as u64, (-15i64) as u64);
    }

    #[test]
    fn the_address_rule() {
        let top = 1u64 << 32;
        assert!(addresses_ok([0, 8, top - 32]));
        assert!(!addresses_ok([0, 8, top - 24]));
        assert!(addresses_ok([5 * top, 5 * top + top - 32, 0]));
        assert!(!addresses_ok([5 * top + top - 8, 0, 0]));
        // The stack at the top of the address space: its last 32 bytes cross.
        assert!(!addresses_ok([u64::MAX - 31 + 8, 0, 0]));
        assert!(addresses_ok([u64::MAX - 31, 0, 0]));
    }
}
