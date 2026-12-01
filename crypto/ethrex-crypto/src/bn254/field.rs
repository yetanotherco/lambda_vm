//! Ordinary residues. Each syscall operand's alignment equals its width, so an
//! operand at any valid Rust address fits in a single 2^32-byte ABI window.
use super::constants::MODULUS;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fp(pub [u64; 4]);

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fp2(pub Fp, pub Fp);

pub(super) trait Field: Copy + Eq {
    const ZERO: Self;
    const ONE: Self;
    fn op<const OP: u64>(&self, rhs: &Self) -> Self;

    #[inline(always)]
    fn mul(&self, rhs: &Self) -> Self {
        self.op::<0>(rhs)
    }
    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        self.op::<1>(rhs)
    }
    #[inline(always)]
    fn sub(&self, rhs: &Self) -> Self {
        self.op::<2>(rhs)
    }
    #[inline(always)]
    fn square(&self) -> Self {
        self.mul(self)
    }
    #[inline(always)]
    fn double(&self) -> Self {
        self.add(self)
    }
    #[inline(always)]
    fn neg(&self) -> Self {
        Self::ZERO.sub(self)
    }
}

macro_rules! field_impl {
    ($ty:ty, $zero:expr, $one:expr, $raw:ident) => {
        impl Field for $ty {
            const ZERO: Self = $zero;
            const ONE: Self = $one;

            #[inline(always)]
            fn op<const OP: u64>(&self, rhs: &Self) -> Self {
                #[cfg(target_arch = "riscv64")]
                {
                    let mut result = core::mem::MaybeUninit::<Self>::uninit();
                    // repr(C), equal size and alignment to the full operand width.
                    // The call initializes every word, including in the extension.
                    unsafe {
                        lambda_vm_syscalls::fp254::$raw(
                            result.as_mut_ptr().cast(),
                            core::ptr::from_ref(self).cast(),
                            core::ptr::from_ref(rhs).cast(),
                            OP,
                        );
                        result.assume_init()
                    }
                }
                #[cfg(not(target_arch = "riscv64"))]
                {
                    let (a, b) = (self.to_ark(), rhs.to_ark());
                    Self::from_ark(match OP {
                        0 => a * b,
                        1 => a + b,
                        2 => a - b,
                        _ => unreachable!(),
                    })
                }
            }
        }
    };
}
field_impl!(Fp, Fp([0; 4]), Fp::small(1), fp_raw);
field_impl!(
    Fp2,
    Fp2(Fp::ZERO, Fp::ZERO),
    Fp2(Fp::ONE, Fp::ZERO),
    fp2_raw
);

impl Fp {
    pub const fn small(n: u64) -> Self {
        Self([n, 0, 0, 0])
    }

    pub fn from_be(bytes: &[u8]) -> Self {
        let mut words = [0; 4];
        for (word, chunk) in words.iter_mut().zip(bytes.rchunks_exact(8)) {
            *word = u64::from_be_bytes(chunk.try_into().unwrap());
        }
        // The provider default reduces even when called outside the EVM range check.
        Self(words).add(&Self::ZERO)
    }

    pub fn write_be(&self, bytes: &mut [u8]) {
        for (chunk, word) in bytes.chunks_exact_mut(8).zip(self.0.iter().rev()) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
    }

    /// Fermat inversion. The fixed exponent is p−2, read most-significant nibble first.
    pub fn inverse(&self) -> Self {
        let mut powers = [Self::ONE; 16];
        powers[1] = *self;
        let mut acc = Self::ONE;
        #[cfg(target_arch = "riscv64")]
        {
            // FP254 preserves the argument registers. Expand the fixed exponent
            // at assembly time so all 256 squares can reuse the same pointers.
            // Each digit selects one initialized, 32-aligned table entry.
            let ptr = core::ptr::addr_of_mut!(acc.0);
            unsafe {
                core::arch::asm!(
                    // Build x² through x¹⁵ into successive slots. FP254 has the
                    // same row cost for a square and a general multiplication.
                    "addi a0, {table}, 32",
                    "mv a2, a0",
                    ".rept 14",
                    "mv a1, a0",
                    "addi a0, a0, 32",
                    "ecall",
                    ".endr",
                    "mv a0, {acc}",
                    "mv a1, {acc}",
                    ".irp limb, {hi}, {mid_hi}, {mid_lo}, {lo}",
                    ".irp shift, 60,56,52,48,44,40,36,32,28,24,20,16,12,8,4,0",
                    "mv a2, a0",
                    ".rept 4",
                    "ecall",
                    ".endr",
                    r".if ((\limb >> \shift) & 15)",
                    r"addi a2, {table}, (((\limb >> \shift) & 15) * 32)",
                    "ecall",
                    ".endif",
                    ".endr",
                    ".endr",
                    hi = const MODULUS[3], mid_hi = const MODULUS[2],
                    mid_lo = const MODULUS[1], lo = const (MODULUS[0]-2),
                    table = in(reg) powers.as_mut_ptr(), acc = in(reg) ptr,
                    out("a0") _, out("a1") _, out("a2") _,
                    in("a3") 0u64, in("a7") lambda_vm_syscalls::fp254::FP254_SYSCALL_NUMBER,
                    options(nostack, preserves_flags),
                );
            }
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            for i in 2..16 {
                powers[i] = powers[i - 1].mul(self);
            }
            let mut exponent = MODULUS;
            exponent[0] -= 2;
            for word in exponent.iter().rev() {
                for nibble in (0..16).rev() {
                    for _ in 0..4 {
                        acc = acc.square();
                    }
                    let digit = (word >> (4 * nibble)) & 15u64;
                    if digit != 0 {
                        acc = acc.mul(&powers[digit as usize]);
                    }
                }
            }
        }
        acc
    }

    #[cfg(not(target_arch = "riscv64"))]
    fn to_ark(self) -> ark_bn254::Fq {
        use ark_ff::{BigInt, PrimeField};
        // Match the syscall domain, including unreduced 256-bit operands.
        ark_bn254::Fq::from_bigint(BigInt(self.0)).unwrap_or_else(|| {
            let mut bytes = [0; 32];
            self.write_be(&mut bytes);
            ark_bn254::Fq::from_be_bytes_mod_order(&bytes)
        })
    }
    #[cfg(not(target_arch = "riscv64"))]
    fn from_ark(n: ark_bn254::Fq) -> Self {
        use ark_ff::PrimeField;
        Self(n.into_bigint().0)
    }
}

impl Fp2 {
    pub fn conjugate(&self) -> Self {
        Self(self.0, self.1.neg())
    }
    pub fn inverse(&self) -> Self {
        let norm_inverse = self.0.square().add(&self.1.square()).inverse();
        Self(self.0.mul(&norm_inverse), self.1.mul(&norm_inverse).neg())
    }
    #[cfg(not(target_arch = "riscv64"))]
    fn to_ark(self) -> ark_bn254::Fq2 {
        ark_bn254::Fq2::new(self.0.to_ark(), self.1.to_ark())
    }
    #[cfg(not(target_arch = "riscv64"))]
    fn from_ark(n: ark_bn254::Fq2) -> Self {
        Self(Fp::from_ark(n.c0), Fp::from_ark(n.c1))
    }
}
