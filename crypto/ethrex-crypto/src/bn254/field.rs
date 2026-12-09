//! Ordinary residues. Each syscall operand's alignment equals its width, so an
//! operand at any valid Rust address fits in a single 2^32-byte ABI window.

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fp(pub [u64; 4]);

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fp2(pub Fp, pub Fp);

use crate::curve::Field;

macro_rules! field_impl {
    ($ty:ty, $zero:expr, $one:expr, $three_halves:expr, $raw:ident) => {
        impl Field for $ty {
            const ZERO: Self = $zero;
            const ONE: Self = $one;
            const THREE_HALVES: Self = $three_halves;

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
                        3 => ark_ff::Field::inverse(&b).expect("inverse of zero"),
                        _ => unreachable!(),
                    })
                }
            }
        }
    };
}
field_impl!(Fp, Fp([0; 4]), Fp::small(1), Fp::THREE_HALVES_VALUE, fp_raw);
field_impl!(
    Fp2,
    Fp2(Fp::ZERO, Fp::ZERO),
    Fp2(Fp::ONE, Fp::ZERO),
    Fp2(Fp::THREE_HALVES_VALUE, Fp::ZERO),
    fp2_raw
);

impl Fp {
    // (p + 3) / 2, one above the canonical half for this modulus.
    const THREE_HALVES_VALUE: Self = {
        let mut value = super::constants::HALF.0;
        value.0[0] += 1;
        value
    };

    pub const fn small(n: u64) -> Self {
        Self([n, 0, 0, 0])
    }

    /// The 32 big-endian bytes as a residue, or `None` at or above `p`:
    /// EIP-196/197 refuse such a coordinate, and so does the provider, even
    /// when its caller skips LEVM's check (it does not reduce).
    pub fn from_be(bytes: &[u8]) -> Option<Self> {
        let mut words = [0; 4];
        for (word, chunk) in words.iter_mut().zip(bytes.rchunks_exact(8)) {
            *word = u64::from_be_bytes(chunk.try_into().unwrap());
        }
        // Little-endian words: compare from the most significant.
        let below = words
            .iter()
            .rev()
            .cmp(super::constants::MODULUS.iter().rev())
            .is_lt();
        below.then_some(Self(words))
    }

    pub fn write_be(&self, bytes: &mut [u8]) {
        for (chunk, word) in bytes.chunks_exact_mut(8).zip(self.0.iter().rev()) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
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
    #[cfg(not(target_arch = "riscv64"))]
    pub(super) fn to_ark(self) -> ark_bn254::Fq2 {
        ark_bn254::Fq2::new(self.0.to_ark(), self.1.to_ark())
    }
    #[cfg(not(target_arch = "riscv64"))]
    fn from_ark(n: ark_bn254::Fq2) -> Self {
        Self(Fp::from_ark(n.c0), Fp::from_ark(n.c1))
    }
}
