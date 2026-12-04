//! The bn254 G1 scalar multiplication call (`ECALL −17`): `R = [K]P`, proven
//! by the BN254 table and its step table ECDAS_BN254.
//!
//! A point is `x` then `y`, each four little-endian 64-bit limbs (no
//! Montgomery form); a scalar is four little-endian limbs, any 256-bit
//! value, multiplied as `K mod r`. The result is written after both inputs
//! are read, so the three places may alias in any way.
//!
//! What a call needs, or the VM stops (the executor refuses it): `P` finite,
//! on `y² = x³ + 3`, with both coordinates below `p`; `K mod r ≠ 0`; each
//! operand 8-aligned and below one `2^32` boundary of its low address word.
//! [`g1_mul`] meets the address rule with aligned copies; the point and the
//! scalar are the caller's to check (an EVM caller answers infinity and the
//! multiples of `r` itself).

/// The call's number in `a7`: `−17`. Must match the executor's
/// `BN254_SYSCALL_NUMBER`.
pub const BN254_SYSCALL_NUMBER: usize = usize::MAX - 16;

/// The multiply operation, the value `a3` holds.
pub const OP_MUL: u64 = 1;

/// A point: `x` then `y`, four little-endian limbs each.
pub type G1 = [u64; 8];
/// A scalar: four little-endian limbs.
pub type Scalar = [u64; 4];

/// The base field's modulus `p`.
pub const P: [u64; 4] = [
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// The group order `r`.
pub const R: [u64; 4] = [
    0x43e1_f593_f000_0001,
    0x2833_e848_79b9_7091,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// A point in a buffer no `2^32` boundary crosses: 64 bytes at a multiple of 64.
#[cfg(target_arch = "riscv64")]
#[repr(C, align(64))]
struct PointBuf(G1);

/// A scalar in a buffer no `2^32` boundary crosses: 32 bytes at a multiple of 32.
#[cfg(target_arch = "riscv64")]
#[repr(C, align(32))]
struct ScalarBuf(Scalar);

/// `*dst = [K]P`.
///
/// # Safety
/// `p` and `k` point to readable values and `dst` to a writable one, each
/// 8-aligned and within one `2^32` window of its low address word; `P` and
/// `K` meet the call's rules (module docs), or the VM stops.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn g1_mul_raw(dst: *mut G1, p: *const G1, k: *const Scalar) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") dst,
            in("a1") p,
            in("a2") k,
            in("a3") OP_MUL,
            in("a7") BN254_SYSCALL_NUMBER,
            options(nostack, preserves_flags),
        )
    }
}

/// `[K]P` through aligned copies of the operands, one call. `P` must be a
/// finite curve point with canonical coordinates and `K mod r` nonzero, or
/// the VM stops.
#[cfg(target_arch = "riscv64")]
pub fn g1_mul(p: &G1, k: &Scalar) -> G1 {
    let mut point = PointBuf(*p);
    let scalar = ScalarBuf(*k);
    let place: *mut G1 = core::ptr::addr_of_mut!(point.0);
    // The result replaces the point's copy: the call reads before it writes.
    unsafe { g1_mul_raw(place, place, &scalar.0) };
    point.0
}

/// Whether `K` is one of `0, r, 2r, 3r, 4r, 5r`: the scalars whose product
/// is infinity, which the call refuses (`6r` is above `2^256`).
pub fn is_zero_residue(k: &Scalar) -> bool {
    let mut multiple = [0u64; 4];
    for _ in 0..6 {
        if *k == multiple {
            return true;
        }
        let mut carry = 0u64;
        for (m, r) in multiple.iter_mut().zip(R) {
            let (s, c1) = m.overflowing_add(r);
            let (s, c2) = s.overflowing_add(carry);
            *m = s;
            carry = u64::from(c1 || c2);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_number_is_minus_17() {
        assert_eq!(BN254_SYSCALL_NUMBER as u64, (-17i64) as u64);
    }

    #[test]
    fn the_zero_residues_are_the_six_multiples_of_r() {
        assert!(is_zero_residue(&[0; 4]));
        assert!(is_zero_residue(&R));
        // 5r, and 5r + 1, 5r − 1.
        let mut five = [0u64; 4];
        let mut carry = 0u128;
        for (i, w) in five.iter_mut().enumerate() {
            let t = u128::from(R[i]) * 5 + carry;
            *w = t as u64;
            carry = t >> 64;
        }
        assert_eq!(carry, 0);
        assert!(is_zero_residue(&five));
        let mut above = five;
        above[0] += 1;
        assert!(!is_zero_residue(&above));
        let mut below = five;
        below[0] -= 1;
        assert!(!is_zero_residue(&below));
        assert!(!is_zero_residue(&[1, 0, 0, 0]));
        assert!(!is_zero_residue(&[u64::MAX; 4]));
    }
}
