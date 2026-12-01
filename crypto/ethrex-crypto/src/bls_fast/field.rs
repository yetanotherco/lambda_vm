//! Ordinary residues. Each operand starts on a power-of-two boundary large
//! enough for the complete syscall access, including both adjacent Fp2 components.
use super::Field;
use crate::kzg::be_limbs;
use crate::kzg_fast::{INV_EXP, P, SQRT_EXP};
use ark_bls12_381::{Fq, Fq2};
use ark_ff::PrimeField;
use ethrex_crypto::CryptoError;

#[repr(C, align(64))]
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct Fp(pub [u64; 6]);

#[repr(C, align(128))]
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct Fp2(pub [[u64; 6]; 2]);

macro_rules! field {
    ($ty:ty, $zero:expr, $one:expr, $raw:ident) => {
        impl Field for $ty {
            const ZERO: Self = $zero;
            const ONE: Self = $one;
            #[inline(always)]
            fn op<const OP: u64>(&self, rhs: &Self) -> Self {
                #[cfg(target_arch = "riscv64")]
                {
                    let mut out = core::mem::MaybeUninit::<Self>::uninit();
                    // Only trailing alignment padding is outside the written payload.
                    unsafe {
                        lambda_vm_syscalls::fp381::$raw(
                            out.as_mut_ptr().cast(),
                            &self.0,
                            &rhs.0,
                            OP,
                        );
                        out.assume_init()
                    }
                }
                #[cfg(not(target_arch = "riscv64"))]
                {
                    let (x, y) = (self.as_ark(), rhs.as_ark());
                    Self::from_ark(match OP {
                        0 => x * y,
                        1 => x + y,
                        2 => x - y,
                        _ => unreachable!(),
                    })
                }
            }
        }
    };
}

field!(Fp, Fp([0; 6]), Fp::small(1), fp_raw);
field!(
    Fp2,
    Fp2::new(Fp::ZERO, Fp::ZERO),
    Fp2::new(Fp::ONE, Fp::ZERO),
    fp2_raw
);

pub(super) trait MapField: Field {
    type Ark: Copy;
    fn from_ark(value: Self::Ark) -> Self;
    fn inverse(&self) -> Self;
    fn sqrt(&self) -> Option<Self>;
    fn sign(&self) -> bool;
}

impl Fp {
    /// (p+1)/2 in canonical limbs.
    pub const HALF: Self = Self([
        0xdcff7fffffffd556,
        0xf55ffff58a9ffff,
        0xb39869507b587b12,
        0xb23ba5c279c2895f,
        0x258dd3db21a5d66b,
        0xd0088f51cbff34d,
    ]);
    pub const fn small(n: u64) -> Self {
        Self([n, 0, 0, 0, 0, 0])
    }

    pub fn read(bytes: &[u8; 48]) -> Result<Self, CryptoError> {
        let words = be_limbs::<6>(bytes);
        words
            .iter()
            .rev()
            .cmp(P.iter().rev())
            .is_lt()
            .then_some(Self(words))
            .ok_or(CryptoError::InvalidInput("fp coordinate >= field modulus"))
    }
    pub fn write(&self, buf: &mut [u8]) {
        for (chunk, word) in buf.chunks_exact_mut(8).zip(self.0.iter().rev()) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
    }

    #[cfg(not(target_arch = "riscv64"))]
    fn as_ark(&self) -> Fq {
        Fq::from_bigint(ark_ff::BigInt(self.0)).expect("canonical field element")
    }

    /// Four-bit fixed exponentiation. The const parameter selects p−2 or
    /// (p+1)/4. Both chains start at 1, including leading zero nibbles.
    fn power<const ROOT: bool>(&self) -> Self {
        let mut table = [Self::ONE; 16];
        table[1] = *self;
        let mut out = Self::ONE;
        #[cfg(target_arch = "riscv64")]
        unsafe {
            // a2 holds the base during table construction. FP381 preserves all
            // registers. The table stride is the aligned size of Fp.
            core::arch::asm!(
                "addi a0, {table}, 64", "mv a2, a0",
                ".rept 14", "mv a1, a0", "addi a0, a0, 64", "ecall", ".endr",
                "mv a0, {out}", "mv a1, a0",
                ".irp limb, {l5},{l4},{l3},{l2},{l1},{l0}",
                ".irp shift, 60,56,52,48,44,40,36,32,28,24,20,16,12,8,4,0",
                "mv a2, a0", ".rept 4", "ecall", ".endr",
                r".if ((\limb >> \shift) & 15)",
                r"addi a2, {table}, (((\limb >> \shift) & 15) * 64)", "ecall", ".endif",
                ".endr", ".endr",
                l5=const exponent(ROOT)[5], l4=const exponent(ROOT)[4],
                l3=const exponent(ROOT)[3], l2=const exponent(ROOT)[2],
                l1=const exponent(ROOT)[1], l0=const exponent(ROOT)[0],
                table=in(reg) table.as_mut_ptr(), out=in(reg) &mut out,
                out("a0") _, out("a1") _, out("a2") _, in("a3") 0u64,
                in("a7") lambda_vm_syscalls::fp381::FP381_SYSCALL_NUMBER,
                options(nostack, preserves_flags)
            );
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            for i in 2..16 {
                table[i] = table[i - 1].mul(self);
            }
            for word in exponent(ROOT).iter().rev() {
                for i in (0..16).rev() {
                    for _ in 0..4 {
                        out = out.square();
                    }
                    let d = ((word >> (4 * i)) & 15) as usize;
                    if d != 0 {
                        out = out.mul(&table[d]);
                    }
                }
            }
        }
        out
    }
}
const fn exponent(root: bool) -> [u64; 6] {
    if root {
        SQRT_EXP
    } else {
        INV_EXP
    }
}

impl MapField for Fp {
    type Ark = Fq;
    fn from_ark(value: Fq) -> Self {
        Self(value.into_bigint().0)
    }
    fn inverse(&self) -> Self {
        self.power::<false>()
    }
    fn sqrt(&self) -> Option<Self> {
        let root = self.power::<true>();
        (root.square() == *self).then_some(root)
    }
    fn sign(&self) -> bool {
        self.0[0] & 1 == 1
    }
}

impl Fp2 {
    pub const fn new(re: Fp, im: Fp) -> Self {
        Self([re.0, im.0])
    }
    pub fn conjugate(&self) -> Self {
        Self::new(Fp(self.0[0]), Fp(self.0[1]).neg())
    }
    #[cfg(not(target_arch = "riscv64"))]
    fn as_ark(&self) -> Fq2 {
        Fq2::new(Fp(self.0[0]).as_ark(), Fp(self.0[1]).as_ark())
    }
}
impl MapField for Fp2 {
    type Ark = Fq2;
    fn from_ark(value: Fq2) -> Self {
        Self::new(Fp::from_ark(value.c0), Fp::from_ark(value.c1))
    }
    fn inverse(&self) -> Self {
        let (a, b) = (Fp(self.0[0]), Fp(self.0[1]));
        let inv = a.square().add(&b.square()).inverse();
        Self::new(a.mul(&inv), b.neg().mul(&inv))
    }
    fn sqrt(&self) -> Option<Self> {
        let (a, b) = (Fp(self.0[0]), Fp(self.0[1]));
        if b == Fp::ZERO {
            return a
                .sqrt()
                .map(|x| Self::new(x, Fp::ZERO))
                .or_else(|| a.neg().sqrt().map(|y| Self::new(Fp::ZERO, y)));
        }
        // If (x+uy)^2=a+ub, then 2x²=a±sqrt(a²+b²) and y=b/(2x).
        // For b!=0 the two candidate x² have product −b²/4, a nonsquare.
        let norm = a.square().add(&b.square()).sqrt()?;
        let half = Fp::HALF;
        let x = a
            .add(&norm)
            .mul(&half)
            .sqrt()
            .or_else(|| a.sub(&norm).mul(&half).sqrt())?;
        let root = Self::new(x, b.mul(&x.double().inverse()));
        (root.square() == *self).then_some(root)
    }
    fn sign(&self) -> bool {
        let re = Fp(self.0[0]);
        if re == Fp::ZERO {
            Fp(self.0[1]).sign()
        } else {
            re.sign()
        }
    }
}
