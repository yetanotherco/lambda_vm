//! The BN254 field calls (FP254 and FP2_254). Values are little-endian
//! integers, with the real component first in Fp2 and `u² = −1`.
//! OP_INV reads X and Y and returns the inverse of Y modulo p. X can alias Y
//! and its value is ignored. Zero modulo p has no inverse and halts. The calls write the canonical
//! residue and permit any aliasing of destination and inputs.

pub use super::fp381::{OP_ADD, OP_INV, OP_MUL, OP_SUB, within_one_window};

pub const FP254_SYSCALL_NUMBER: usize = usize::MAX - 20;
pub const FP2_254_SYSCALL_NUMBER: usize = usize::MAX - 21;

/// A BN254 base-field element, four little-endian words.
pub type Fp = [u64; 4];
/// A BN254 quadratic-extension element, `c0 + c1·u`.
pub type Fp2 = [Fp; 2];

/// Base field modulus.
pub const P254: Fp = [
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// `*dst = x op y` (or the inverse of Y for [`OP_INV`]) in the base field.
///
/// # Safety
/// Both inputs must be readable and the destination writable. Each pointer
/// must be 8-aligned and its value must stay within one low-word 2^32 window.
/// The operation must be one of [`OP_MUL`], [`OP_ADD`], [`OP_SUB`] and [`OP_INV`].
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn fp_raw(dst: *mut Fp, x: *const Fp, y: *const Fp, op: u64) {
    unsafe { super::fp381::field_raw::<Fp, FP254_SYSCALL_NUMBER>(dst, x, y, op) }
}

/// `*dst = x op y` (or the inverse of Y for [`OP_INV`]) in the quadratic extension.
///
/// # Safety
/// The same conditions as [`fp_raw`] apply to Fp2 values.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn fp2_raw(dst: *mut Fp2, x: *const Fp2, y: *const Fp2, op: u64) {
    unsafe { super::fp381::field_raw::<Fp2, FP2_254_SYSCALL_NUMBER>(dst, x, y, op) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bn254_syscall_numbers() {
        assert_eq!(FP254_SYSCALL_NUMBER as u64, (-21i64) as u64);
        assert_eq!(FP2_254_SYSCALL_NUMBER as u64, (-22i64) as u64);
    }
}
