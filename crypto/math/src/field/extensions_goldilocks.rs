//! Quadratic and cubic extensions of the Goldilocks field.
//!
//! These extensions use the optimized Goldilocks implementation (no Montgomery form).
//!

use crate::field::{
    element::FieldElement,
    errors::FieldError,
    goldilocks::{
        GOLDILOCKS_PRIME, GoldilocksField, dot_product_2, dot_product_3, dot_product_4,
        mul_by_7_raw,
    },
    traits::{HasDefaultTranscript, IsField, IsSubFieldOf},
};
use crate::traits::{AsBytes, ByteConversion};

/// The two limbs as the cubic's three are written: big-endian from the top
/// limb, little-endian from the bottom one.
impl ByteConversion for [FpE; 2] {
    const BYTE_LEN: usize = 16;

    #[cfg(feature = "alloc")]
    fn to_bytes_be(&self) -> alloc::vec::Vec<u8> {
        let mut bytes = ByteConversion::to_bytes_be(&self[1]);
        bytes.extend(ByteConversion::to_bytes_be(&self[0]));
        bytes
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_le(&self) -> alloc::vec::Vec<u8> {
        let mut bytes = ByteConversion::to_bytes_le(&self[0]);
        bytes.extend(ByteConversion::to_bytes_le(&self[1]));
        bytes
    }

    fn from_bytes_be(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 2 {
            return Err(crate::errors::ByteConversionError::FromBEBytesError);
        }
        let x1 = FieldElement::from_bytes_be(&bytes[0..N])?;
        let x0 = FieldElement::from_bytes_be(&bytes[N..N * 2])?;
        Ok([x0, x1])
    }

    fn from_bytes_le(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 2 {
            return Err(crate::errors::ByteConversionError::FromLEBytesError);
        }
        let x0 = FieldElement::from_bytes_le(&bytes[0..N])?;
        let x1 = FieldElement::from_bytes_le(&bytes[N..N * 2])?;
        Ok([x0, x1])
    }
}

impl ByteConversion for [FpE; 3] {
    const BYTE_LEN: usize = 24;

    #[cfg(feature = "alloc")]
    fn to_bytes_be(&self) -> alloc::vec::Vec<u8> {
        let mut bytes = ByteConversion::to_bytes_be(&self[2]);
        bytes.extend(ByteConversion::to_bytes_be(&self[1]));
        bytes.extend(ByteConversion::to_bytes_be(&self[0]));
        bytes
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_le(&self) -> alloc::vec::Vec<u8> {
        let mut bytes = ByteConversion::to_bytes_le(&self[0]);
        bytes.extend(ByteConversion::to_bytes_le(&self[1]));
        bytes.extend(ByteConversion::to_bytes_le(&self[2]));
        bytes
    }

    fn from_bytes_be(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 3 {
            return Err(crate::errors::ByteConversionError::FromBEBytesError);
        }
        let x2 = FieldElement::from_bytes_be(&bytes[0..N])?;
        let x1 = FieldElement::from_bytes_be(&bytes[N..N * 2])?;
        let x0 = FieldElement::from_bytes_be(&bytes[N * 2..N * 3])?;
        Ok([x0, x1, x2])
    }

    fn from_bytes_le(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 3 {
            return Err(crate::errors::ByteConversionError::FromLEBytesError);
        }
        let x0 = FieldElement::from_bytes_le(&bytes[0..N])?;
        let x1 = FieldElement::from_bytes_le(&bytes[N..N * 2])?;
        let x2 = FieldElement::from_bytes_le(&bytes[N * 2..N * 3])?;
        Ok([x0, x1, x2])
    }
}

impl ByteConversion for [FpE; 4] {
    const BYTE_LEN: usize = 32;

    #[cfg(feature = "alloc")]
    fn to_bytes_be(&self) -> alloc::vec::Vec<u8> {
        let mut bytes = ByteConversion::to_bytes_be(&self[3]);
        bytes.extend(ByteConversion::to_bytes_be(&self[2]));
        bytes.extend(ByteConversion::to_bytes_be(&self[1]));
        bytes.extend(ByteConversion::to_bytes_be(&self[0]));
        bytes
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_le(&self) -> alloc::vec::Vec<u8> {
        let mut bytes = ByteConversion::to_bytes_le(&self[0]);
        bytes.extend(ByteConversion::to_bytes_le(&self[1]));
        bytes.extend(ByteConversion::to_bytes_le(&self[2]));
        bytes.extend(ByteConversion::to_bytes_le(&self[3]));
        bytes
    }

    fn from_bytes_be(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 4 {
            return Err(crate::errors::ByteConversionError::FromBEBytesError);
        }
        let x3 = FieldElement::from_bytes_be(&bytes[0..N])?;
        let x2 = FieldElement::from_bytes_be(&bytes[N..N * 2])?;
        let x1 = FieldElement::from_bytes_be(&bytes[N * 2..N * 3])?;
        let x0 = FieldElement::from_bytes_be(&bytes[N * 3..N * 4])?;
        Ok([x0, x1, x2, x3])
    }

    fn from_bytes_le(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 4 {
            return Err(crate::errors::ByteConversionError::FromLEBytesError);
        }
        let x0 = FieldElement::from_bytes_le(&bytes[0..N])?;
        let x1 = FieldElement::from_bytes_le(&bytes[N..N * 2])?;
        let x2 = FieldElement::from_bytes_le(&bytes[N * 2..N * 3])?;
        let x3 = FieldElement::from_bytes_le(&bytes[N * 3..N * 4])?;
        Ok([x0, x1, x2, x3])
    }
}

// =====================================================
// QUADRATIC EXTENSION (Fp2)
// =====================================================
// The quadratic extension is constructed using x^2 - 7,
// where 7 is a quadratic non-residue in the Goldilocks field.
// This means Fp2 = Fp[x] / (x^2 - 7)
// Elements are represented as a0 + a1*w where w^2 = 7

pub(crate) type FpE = FieldElement<GoldilocksField>;

/// Degree 2 extension field of Goldilocks
#[derive(Copy, Clone, Debug)]
pub struct Degree2GoldilocksExtensionField;

impl IsField for Degree2GoldilocksExtensionField {
    type BaseType = [FpE; 2];

    /// Returns the component-wise addition of `a` and `b`
    #[inline(always)]
    fn add(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        [a[0] + b[0], a[1] + b[1]]
    }

    /// Multiplication using fused dot products for fewer reductions.
    /// (a0 + a1*w) * (b0 + b1*w) = (a0*b0 + 7*a1*b1) + (a0*b1 + a1*b0)*w
    ///
    /// Uses dot_product_2 to compute each output component with a single
    /// reduce128 instead of separate mul + reduce per product.
    #[inline(always)]
    fn mul(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        let (a0, a1) = (*a[0].value(), *a[1].value());
        let (b0, b1) = (*b[0].value(), *b[1].value());
        let b1_7 = mul_by_7_raw(b1);

        // c0 = a0*b0 + a1*(7*b1)
        let c0 = dot_product_2(a0, b0, a1, b1_7);
        // c1 = a0*b1 + a1*b0
        let c1 = dot_product_2(a0, b1, a1, b0);

        [FpE::from_raw(c0), FpE::from_raw(c1)]
    }

    /// Squaring using fused dot product for the first component.
    /// (a0 + a1*w)^2 = (a0^2 + 7*a1^2) + 2*a0*a1*w
    #[inline(always)]
    fn square(a: &Self::BaseType) -> Self::BaseType {
        let (a0, a1) = (*a[0].value(), *a[1].value());
        let a1_7 = mul_by_7_raw(a1);

        // c0 = a0*a0 + a1*(7*a1) via single-reduction dot product
        let c0 = dot_product_2(a0, a0, a1, a1_7);
        // c1 = 2 * a0 * a1
        let c1 = <GoldilocksField as IsField>::mul(&a0, &a1);
        let c1 = GoldilocksField::double(&c1);

        [FpE::from_raw(c0), FpE::from_raw(c1)]
    }

    /// Returns the component-wise subtraction of `a` and `b`
    #[inline(always)]
    fn sub(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        [a[0] - b[0], a[1] - b[1]]
    }

    /// Returns the component-wise negation of `a`
    #[inline(always)]
    fn neg(a: &Self::BaseType) -> Self::BaseType {
        [-&a[0], -&a[1]]
    }

    /// Returns the multiplicative inverse of `a`:
    /// (a0 + a1*w)^-1 = (a0 - a1*w) / (a0^2 - W*a1^2)
    fn inv(a: &Self::BaseType) -> Result<Self::BaseType, FieldError> {
        let a0_sq = a[0].square();
        let a1_sq = a[1].square();
        let w_a1_sq = mul_by_7(&a1_sq);
        let norm = a0_sq - w_a1_sq;
        let norm_inv = norm.inv()?;
        Ok([a[0] * norm_inv, -a[1] * norm_inv])
    }

    fn div(a: &Self::BaseType, b: &Self::BaseType) -> Result<Self::BaseType, FieldError> {
        let b_inv = Self::inv(b)?;
        Ok(<Self as IsField>::mul(a, &b_inv))
    }

    fn eq(a: &Self::BaseType, b: &Self::BaseType) -> bool {
        a[0] == b[0] && a[1] == b[1]
    }

    fn zero() -> Self::BaseType {
        [FpE::zero(), FpE::zero()]
    }

    fn one() -> Self::BaseType {
        [FpE::one(), FpE::zero()]
    }

    fn from_u64(x: u64) -> Self::BaseType {
        [FpE::from(x), FpE::zero()]
    }

    fn from_base_type(x: Self::BaseType) -> Self::BaseType {
        x
    }

    fn canonicalize(a: &Self::BaseType) -> Self::BaseType {
        a.map(|limb| FpE::from_raw(limb.canonical_u64()))
    }

    fn double(a: &Self::BaseType) -> Self::BaseType {
        [a[0].double(), a[1].double()]
    }
}

impl IsSubFieldOf<Degree2GoldilocksExtensionField> for GoldilocksField {
    // The base×ext ops run in the constraint-eval hot loop from downstream
    // crates; these impls are concrete (non-generic), so without the
    // attribute they compile as cross-crate calls under the default
    // no-LTO release profile — unlike the #[inline(always)] IsField ops.
    #[inline(always)]
    fn mul(
        a: &Self::BaseType,
        b: &<Degree2GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree2GoldilocksExtensionField as IsField>::BaseType {
        let c0 = FpE::from_raw(<Self as IsField>::mul(a, b[0].value()));
        let c1 = FpE::from_raw(<Self as IsField>::mul(a, b[1].value()));
        [c0, c1]
    }

    #[inline(always)]
    fn add(
        a: &Self::BaseType,
        b: &<Degree2GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree2GoldilocksExtensionField as IsField>::BaseType {
        let c0 = FpE::from_raw(<Self as IsField>::add(a, b[0].value()));
        [c0, b[1]]
    }

    fn div(
        a: &Self::BaseType,
        b: &<Degree2GoldilocksExtensionField as IsField>::BaseType,
    ) -> Result<<Degree2GoldilocksExtensionField as IsField>::BaseType, FieldError> {
        let b_inv = Degree2GoldilocksExtensionField::inv(b)?;
        Ok(<Self as IsSubFieldOf<Degree2GoldilocksExtensionField>>::mul(a, &b_inv))
    }

    #[inline(always)]
    fn sub(
        a: &Self::BaseType,
        b: &<Degree2GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree2GoldilocksExtensionField as IsField>::BaseType {
        let c0 = FpE::from_raw(<Self as IsField>::sub(a, b[0].value()));
        let c1 = FpE::from_raw(<Self as IsField>::neg(b[1].value()));
        [c0, c1]
    }

    #[inline(always)]
    fn embed(a: Self::BaseType) -> <Degree2GoldilocksExtensionField as IsField>::BaseType {
        [FpE::from_raw(a), FpE::zero()]
    }

    #[cfg(feature = "alloc")]
    fn to_subfield_vec(
        b: <Degree2GoldilocksExtensionField as IsField>::BaseType,
    ) -> alloc::vec::Vec<Self::BaseType> {
        b.into_iter().map(|x| x.to_raw()).collect()
    }
}

/// Field element type for the quadratic extension of native Goldilocks
pub type Fp2E = FieldElement<Degree2GoldilocksExtensionField>;

impl Fp2E {
    /// Returns the conjugate of self: conjugate(a0 + a1*w) = a0 - a1*w
    pub fn conjugate(&self) -> Self {
        Self::new([self.value()[0], -self.value()[1]])
    }

    /// Create a field element from an i64.
    /// Negative values are converted to their field equivalents: -x becomes p - x.
    pub fn from_i64(value: i64) -> Self {
        Self::from(value)
    }
}

// =====================================================
// CUBIC EXTENSION (Fp3)
// =====================================================
// The cubic extension is constructed using x^3 - 2,
// where 2 is a cubic non-residue in the Goldilocks field.
// This means Fp3 = Fp[x] / (x^3 - 2)
// Elements are represented as a0 + a1*w + a2*w^2 where w^3 = 2

/// Degree 3 extension field of Goldilocks
#[derive(Copy, Clone, Debug)]
pub struct Degree3GoldilocksExtensionField;

impl IsField for Degree3GoldilocksExtensionField {
    type BaseType = [FpE; 3];

    /// Returns the component-wise addition of `a` and `b`
    #[inline(always)]
    fn add(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        crate::opcount::hit(crate::opcount::k::EXT_ADD);
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }

    /// Multiplication using schoolbook with fused dot products.
    /// (a0 + a1*w + a2*w^2) * (b0 + b1*w + b2*w^2) mod (w^3 - 2)
    ///
    /// Expanding and applying w^3 = 2:
    ///   c0 = a0*b0 + 2*(a1*b2 + a2*b1)
    ///   c1 = a0*b1 + a1*b0 + 2*a2*b2
    ///   c2 = a0*b2 + a1*b1 + a2*b0
    ///
    /// Each component is computed as a single dot_product_3 (9 raw muls,
    /// 3 reduce128 calls) instead of Karatsuba (6 muls, 6 reduce128 + many
    /// add/sub). The reduction savings outweigh the extra multiplications.
    #[inline(always)]
    fn mul(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        crate::opcount::hit(crate::opcount::k::EXT_MUL);
        let (a0, a1, a2) = (*a[0].value(), *a[1].value(), *a[2].value());
        let (b0, b1, b2) = (*b[0].value(), *b[1].value(), *b[2].value());

        // Precompute 2*b1 and 2*b2 for the w^3 = 2 reduction
        let b1_2 = GoldilocksField::double(&b1);
        let b2_2 = GoldilocksField::double(&b2);

        // c0 = a0*b0 + a1*(2*b2) + a2*(2*b1)
        let c0 = dot_product_3(a0, b0, a1, b2_2, a2, b1_2);
        // c1 = a0*b1 + a1*b0 + a2*(2*b2)
        let c1 = dot_product_3(a0, b1, a1, b0, a2, b2_2);
        // c2 = a0*b2 + a1*b1 + a2*b0
        let c2 = dot_product_3(a0, b2, a1, b1, a2, b0);

        [FpE::from_raw(c0), FpE::from_raw(c1), FpE::from_raw(c2)]
    }

    /// Squaring using fused dot products.
    /// (a0 + a1*w + a2*w^2)^2 mod (w^3 - 2):
    ///   c0 = a0^2 + 4*a1*a2
    ///   c1 = 2*a0*a1 + 2*a2^2
    ///   c2 = 2*a0*a2 + a1^2
    #[inline(always)]
    fn square(a: &Self::BaseType) -> Self::BaseType {
        crate::opcount::hit(crate::opcount::k::EXT_SQUARE);
        let (a0, a1, a2) = (*a[0].value(), *a[1].value(), *a[2].value());

        let a0_2 = GoldilocksField::double(&a0);
        let a2_4 = GoldilocksField::double(&GoldilocksField::double(&a2));

        // c0 = a0*a0 + a1*(4*a2) — using dot_product_2
        let c0 = dot_product_2(a0, a0, a1, a2_4);
        // c1 = (2*a0)*a1 + (2*a2)*a2 — using dot_product_2
        let a2_2 = GoldilocksField::double(&a2);
        let c1 = dot_product_2(a0_2, a1, a2_2, a2);
        // c2 = a1*a1 + (2*a0)*a2 — using dot_product_2
        let c2 = dot_product_2(a1, a1, a0_2, a2);

        [FpE::from_raw(c0), FpE::from_raw(c1), FpE::from_raw(c2)]
    }

    /// Returns the component-wise subtraction of `a` and `b`
    #[inline(always)]
    fn sub(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        crate::opcount::hit(crate::opcount::k::EXT_SUB);
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    /// Returns the component-wise negation of `a`
    #[inline(always)]
    fn neg(a: &Self::BaseType) -> Self::BaseType {
        crate::opcount::hit(crate::opcount::k::EXT_NEG);
        [-a[0], -a[1], -a[2]]
    }

    /// Returns the multiplicative inverse of `a`
    fn inv(a: &Self::BaseType) -> Result<Self::BaseType, FieldError> {
        crate::opcount::hit(crate::opcount::k::EXT_INV);
        let a0_sq = a[0].square();
        let a1_sq = a[1].square();
        let a2_sq = a[2].square();

        // Compute the norm: N = a0^3 + 2*a1^3 + 4*a2^3 - 6*a0*a1*a2
        let a0_cubed = a0_sq * a[0];
        let a1_cubed = a1_sq * a[1];
        let a2_cubed = a2_sq * a[2];
        let a0a1a2 = a[0] * a[1] * a[2];

        // N = a0^3 + 2*a1^3 + 4*a2^3 - 6*a0*a1*a2
        let norm = a0_cubed + a1_cubed.double() + a2_cubed.double().double()
            - (a0a1a2.double() + a0a1a2).double();

        let norm_inv = norm.inv()?;

        // inv[0] = (a0^2 - 2*a1*a2) / N
        // inv[1] = (2*a2^2 - a0*a1) / N
        // inv[2] = (a1^2 - a0*a2) / N
        let a1a2 = a[1] * a[2];
        let a0a1 = a[0] * a[1];
        let a0a2 = a[0] * a[2];

        Ok([
            (a0_sq - a1a2.double()) * norm_inv,
            (a2_sq.double() - a0a1) * norm_inv,
            (a1_sq - a0a2) * norm_inv,
        ])
    }

    fn div(a: &Self::BaseType, b: &Self::BaseType) -> Result<Self::BaseType, FieldError> {
        let b_inv = Self::inv(b)?;
        Ok(<Self as IsField>::mul(a, &b_inv))
    }

    fn eq(a: &Self::BaseType, b: &Self::BaseType) -> bool {
        a[0] == b[0] && a[1] == b[1] && a[2] == b[2]
    }

    fn zero() -> Self::BaseType {
        [FpE::zero(), FpE::zero(), FpE::zero()]
    }

    fn one() -> Self::BaseType {
        [FpE::one(), FpE::zero(), FpE::zero()]
    }

    fn from_u64(x: u64) -> Self::BaseType {
        [FpE::from(x), FpE::zero(), FpE::zero()]
    }

    fn from_base_type(x: Self::BaseType) -> Self::BaseType {
        x
    }

    fn canonicalize(a: &Self::BaseType) -> Self::BaseType {
        a.map(|limb| FpE::from_raw(limb.canonical_u64()))
    }

    fn double(a: &Self::BaseType) -> Self::BaseType {
        crate::opcount::hit(crate::opcount::k::EXT_DOUBLE);
        [a[0].double(), a[1].double(), a[2].double()]
    }
}

impl IsSubFieldOf<Degree3GoldilocksExtensionField> for GoldilocksField {
    // The base×ext ops run in the constraint-eval hot loop from downstream
    // crates (the evaluator's eval·β fold and every LogUp fingerprint term);
    // these impls are concrete (non-generic), so without the attribute they
    // compile as cross-crate calls under the default no-LTO release profile —
    // unlike the #[inline(always)] IsField ops.
    #[inline(always)]
    fn mul(
        a: &Self::BaseType,
        b: &<Degree3GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree3GoldilocksExtensionField as IsField>::BaseType {
        crate::opcount::hit(crate::opcount::k::MIX_MUL);
        let c0 = FpE::from_raw(<Self as IsField>::mul(a, b[0].value()));
        let c1 = FpE::from_raw(<Self as IsField>::mul(a, b[1].value()));
        let c2 = FpE::from_raw(<Self as IsField>::mul(a, b[2].value()));
        [c0, c1, c2]
    }

    #[inline(always)]
    fn add(
        a: &Self::BaseType,
        b: &<Degree3GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree3GoldilocksExtensionField as IsField>::BaseType {
        crate::opcount::hit(crate::opcount::k::MIX_ADD);
        let c0 = FpE::from_raw(<Self as IsField>::add(a, b[0].value()));
        [c0, b[1], b[2]]
    }

    fn div(
        a: &Self::BaseType,
        b: &<Degree3GoldilocksExtensionField as IsField>::BaseType,
    ) -> Result<<Degree3GoldilocksExtensionField as IsField>::BaseType, FieldError> {
        let b_inv = Degree3GoldilocksExtensionField::inv(b)?;
        Ok(<Self as IsSubFieldOf<Degree3GoldilocksExtensionField>>::mul(a, &b_inv))
    }

    #[inline(always)]
    fn sub(
        a: &Self::BaseType,
        b: &<Degree3GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree3GoldilocksExtensionField as IsField>::BaseType {
        crate::opcount::hit(crate::opcount::k::MIX_SUB);
        let c0 = FpE::from_raw(<Self as IsField>::sub(a, b[0].value()));
        let c1 = FpE::from_raw(<Self as IsField>::neg(b[1].value()));
        let c2 = FpE::from_raw(<Self as IsField>::neg(b[2].value()));
        [c0, c1, c2]
    }

    #[inline(always)]
    fn embed(a: Self::BaseType) -> <Degree3GoldilocksExtensionField as IsField>::BaseType {
        [FpE::from_raw(a), FpE::zero(), FpE::zero()]
    }

    #[cfg(feature = "alloc")]
    fn to_subfield_vec(
        b: <Degree3GoldilocksExtensionField as IsField>::BaseType,
    ) -> alloc::vec::Vec<Self::BaseType> {
        b.into_iter().map(|x| x.to_raw()).collect()
    }
}

/// Field element type for the cubic extension of native Goldilocks
pub type Fp3E = FieldElement<Degree3GoldilocksExtensionField>;

impl Fp3E {
    /// Create a field element from an i64.
    /// Negative values are converted to their field equivalents: -x becomes p - x.
    pub fn from_i64(value: i64) -> Self {
        Self::from(value)
    }
}

// =====================================================
// QUARTIC EXTENSION (Fp4)
// =====================================================
// The quartic extension is constructed using x^4 - 7.
// Irreducibility (binomial criterion, Lidl-Niederreiter Thm 3.75): x^4 - a is
// irreducible over F_p iff a is not a square in F_p (the only prime factor of 4
// is 2) and p = 1 mod 4. Goldilocks p - 1 = 2^32 * (2^32 - 1), so p = 1 mod 4,
// and 7 is the quadratic non-residue the Fp2 tower already uses. Pinned by
// `quartic_modulus_is_irreducible` in the tests.
// This means Fp4 = Fp[x] / (x^4 - 7)
// Elements are represented as a0 + a1*v + a2*v^2 + a3*v^3 where v^4 = 7.
// Basis (1, v, v^2, v^3), coordinate order 0..3 everywhere (serialization,
// transcript sampling, device layout).

/// The quartic non-residue: v^4 = W4.
pub const QUARTIC_NONRESIDUE: u64 = 7;

/// Degree 4 extension field of Goldilocks
#[derive(Copy, Clone, Debug)]
pub struct Degree4GoldilocksExtensionField;

impl IsField for Degree4GoldilocksExtensionField {
    type BaseType = [FpE; 4];

    #[inline(always)]
    fn add(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
    }

    /// Schoolbook with fused dot products, reducing with v^4 = 7:
    ///   c0 = a0*b0 + 7*(a1*b3 + a2*b2 + a3*b1)
    ///   c1 = a0*b1 + a1*b0 + 7*(a2*b3 + a3*b2)
    ///   c2 = a0*b2 + a1*b1 + a2*b0 + 7*a3*b3
    ///   c3 = a0*b3 + a1*b2 + a2*b1 + a3*b0
    /// 16 raw products and 4 reductions (cubic: 9 and 3).
    #[inline(always)]
    fn mul(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        let (a0, a1, a2, a3) = (*a[0].value(), *a[1].value(), *a[2].value(), *a[3].value());
        let (b0, b1, b2, b3) = (*b[0].value(), *b[1].value(), *b[2].value(), *b[3].value());
        let b1_7 = mul_by_7_raw(b1);
        let b2_7 = mul_by_7_raw(b2);
        let b3_7 = mul_by_7_raw(b3);

        let c0 = dot_product_4(a0, b0, a1, b3_7, a2, b2_7, a3, b1_7);
        let c1 = dot_product_4(a0, b1, a1, b0, a2, b3_7, a3, b2_7);
        let c2 = dot_product_4(a0, b2, a1, b1, a2, b0, a3, b3_7);
        let c3 = dot_product_4(a0, b3, a1, b2, a2, b1, a3, b0);

        [
            FpE::from_raw(c0),
            FpE::from_raw(c1),
            FpE::from_raw(c2),
            FpE::from_raw(c3),
        ]
    }

    /// (a0 + a1 v + a2 v^2 + a3 v^3)^2 mod (v^4 - 7):
    ///   c0 = a0^2 + 7*(2*a1*a3 + a2^2)
    ///   c1 = 2*a0*a1 + 14*a2*a3
    ///   c2 = 2*a0*a2 + a1^2 + 7*a3^2
    ///   c3 = 2*a0*a3 + 2*a1*a2
    #[inline(always)]
    fn square(a: &Self::BaseType) -> Self::BaseType {
        let (a0, a1, a2, a3) = (*a[0].value(), *a[1].value(), *a[2].value(), *a[3].value());
        let a0_2 = GoldilocksField::double(&a0);
        let a1_2 = GoldilocksField::double(&a1);
        let a2_7 = mul_by_7_raw(a2);
        let a3_7 = mul_by_7_raw(a3);
        let a3_14 = GoldilocksField::double(&a3_7);

        let c0 = dot_product_3(a0, a0, a1, a3_14, a2, a2_7);
        let c1 = dot_product_2(a0_2, a1, a2, a3_14);
        let c2 = dot_product_3(a0_2, a2, a1, a1, a3, a3_7);
        let c3 = dot_product_2(a0_2, a3, a1_2, a2);

        [
            FpE::from_raw(c0),
            FpE::from_raw(c1),
            FpE::from_raw(c2),
            FpE::from_raw(c3),
        ]
    }

    #[inline(always)]
    fn sub(a: &Self::BaseType, b: &Self::BaseType) -> Self::BaseType {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
    }

    #[inline(always)]
    fn neg(a: &Self::BaseType) -> Self::BaseType {
        [-a[0], -a[1], -a[2], -a[3]]
    }

    /// Inverse through the tower Fp4 = Fp2[v]/(v^2 - u), u = v^2, u^2 = 7.
    /// Write a = A + B v with A = a0 + a2 u, B = a1 + a3 u in Fp2. Then
    /// a^{-1} = (A - B v) / N with N = A^2 - u B^2 in Fp2:
    ///   N0 = a0^2 + 7 a2^2 - 14 a1 a3,   N1 = 2 a0 a2 - a1^2 - 7 a3^2
    /// and N^{-1} = (N0 - N1 u) / (N0^2 - 7 N1^2): one base inversion.
    fn inv(a: &Self::BaseType) -> Result<Self::BaseType, FieldError> {
        let (a0, a1, a2, a3) = (*a[0].value(), *a[1].value(), *a[2].value(), *a[3].value());
        let a2_7 = mul_by_7_raw(a2);
        let a3_7 = mul_by_7_raw(a3);
        let a3_14 = GoldilocksField::double(&a3_7);
        // N0 = a0*a0 + a2*(7 a2) - a1*(14 a3)
        let n0 = FpE::from_raw(dot_product_2(a0, a0, a2, a2_7))
            - FpE::from_raw(<GoldilocksField as IsField>::mul(&a1, &a3_14));
        // N1 = (2 a0)*a2 - (a1*a1 + a3*(7 a3))
        let n1 = FpE::from_raw(<GoldilocksField as IsField>::mul(
            &GoldilocksField::double(&a0),
            &a2,
        )) - FpE::from_raw(dot_product_2(a1, a1, a3, a3_7));
        // d = N0^2 - 7 N1^2
        let d = n0.square() - mul_by_7(&n1.square());
        let d_inv = d.inv()?;
        let m0 = n0 * d_inv;
        let m1 = -(n1 * d_inv);
        let (m0r, m1r) = (*m0.value(), *m1.value());
        let m1_7 = mul_by_7_raw(m1r);
        // (A - B v)(m0 + m1 u), u = v^2:
        //   r0 = a0 m0 + 7 a2 m1,  r2 = a0 m1 + a2 m0
        //   r1 = -(a1 m0 + 7 a3 m1),  r3 = -(a1 m1 + a3 m0)
        let r0 = dot_product_2(a0, m0r, a2, m1_7);
        let r1 = dot_product_2(a1, m0r, a3, m1_7);
        let r2 = dot_product_2(a0, m1r, a2, m0r);
        let r3 = dot_product_2(a1, m1r, a3, m0r);
        Ok([
            FpE::from_raw(r0),
            -FpE::from_raw(r1),
            FpE::from_raw(r2),
            -FpE::from_raw(r3),
        ])
    }

    fn div(a: &Self::BaseType, b: &Self::BaseType) -> Result<Self::BaseType, FieldError> {
        let b_inv = Self::inv(b)?;
        Ok(<Self as IsField>::mul(a, &b_inv))
    }

    fn eq(a: &Self::BaseType, b: &Self::BaseType) -> bool {
        a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3]
    }

    fn zero() -> Self::BaseType {
        [FpE::zero(), FpE::zero(), FpE::zero(), FpE::zero()]
    }

    fn one() -> Self::BaseType {
        [FpE::one(), FpE::zero(), FpE::zero(), FpE::zero()]
    }

    fn from_u64(x: u64) -> Self::BaseType {
        [FpE::from(x), FpE::zero(), FpE::zero(), FpE::zero()]
    }

    fn from_base_type(x: Self::BaseType) -> Self::BaseType {
        x
    }

    fn canonicalize(a: &Self::BaseType) -> Self::BaseType {
        a.map(|limb| FpE::from_raw(limb.canonical_u64()))
    }

    fn double(a: &Self::BaseType) -> Self::BaseType {
        [a[0].double(), a[1].double(), a[2].double(), a[3].double()]
    }
}

impl IsSubFieldOf<Degree4GoldilocksExtensionField> for GoldilocksField {
    #[inline(always)]
    fn mul(
        a: &Self::BaseType,
        b: &<Degree4GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree4GoldilocksExtensionField as IsField>::BaseType {
        [
            FpE::from_raw(<Self as IsField>::mul(a, b[0].value())),
            FpE::from_raw(<Self as IsField>::mul(a, b[1].value())),
            FpE::from_raw(<Self as IsField>::mul(a, b[2].value())),
            FpE::from_raw(<Self as IsField>::mul(a, b[3].value())),
        ]
    }

    #[inline(always)]
    fn add(
        a: &Self::BaseType,
        b: &<Degree4GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree4GoldilocksExtensionField as IsField>::BaseType {
        let c0 = FpE::from_raw(<Self as IsField>::add(a, b[0].value()));
        [c0, b[1], b[2], b[3]]
    }

    fn div(
        a: &Self::BaseType,
        b: &<Degree4GoldilocksExtensionField as IsField>::BaseType,
    ) -> Result<<Degree4GoldilocksExtensionField as IsField>::BaseType, FieldError> {
        let b_inv = Degree4GoldilocksExtensionField::inv(b)?;
        Ok(<Self as IsSubFieldOf<Degree4GoldilocksExtensionField>>::mul(a, &b_inv))
    }

    #[inline(always)]
    fn sub(
        a: &Self::BaseType,
        b: &<Degree4GoldilocksExtensionField as IsField>::BaseType,
    ) -> <Degree4GoldilocksExtensionField as IsField>::BaseType {
        let c0 = FpE::from_raw(<Self as IsField>::sub(a, b[0].value()));
        [c0, -b[1], -b[2], -b[3]]
    }

    #[inline(always)]
    fn embed(a: Self::BaseType) -> <Degree4GoldilocksExtensionField as IsField>::BaseType {
        [FpE::from_raw(a), FpE::zero(), FpE::zero(), FpE::zero()]
    }

    #[cfg(feature = "alloc")]
    fn to_subfield_vec(
        b: <Degree4GoldilocksExtensionField as IsField>::BaseType,
    ) -> alloc::vec::Vec<Self::BaseType> {
        b.into_iter().map(|x| x.to_raw()).collect()
    }
}

/// Field element type for the quartic extension of native Goldilocks
pub type Fp4E = FieldElement<Degree4GoldilocksExtensionField>;

impl Fp4E {
    /// Create a field element from an i64.
    /// Negative values are converted to their field equivalents: -x becomes p - x.
    pub fn from_i64(value: i64) -> Self {
        Self::from(value)
    }

    /// The Frobenius map x -> x^p. Since v^p = v * 7^((p-1)/4), coordinate i
    /// is scaled by gamma^i with gamma = 7^((p-1)/4), a primitive 4th root of
    /// unity in F_p (7 is a non-square, so gamma^2 = -1).
    pub fn frobenius(&self) -> Self {
        let gamma = FpE::from(QUARTIC_NONRESIDUE).pow((GOLDILOCKS_PRIME - 1) / 4);
        let g2 = gamma.square();
        let g3 = g2 * gamma;
        let c = self.value();
        Self::new([c[0], c[1] * gamma, c[2] * g2, c[3] * g3])
    }
}

// =====================================================
// TRAIT IMPLEMENTATIONS FOR PROVER/VERIFIER
// =====================================================

impl ByteConversion for FieldElement<Degree3GoldilocksExtensionField> {
    const BYTE_LEN: usize = 24;

    #[inline(always)]
    fn write_bytes_be(&self, buf: &mut [u8]) {
        debug_assert!(buf.len() >= 24);
        let components = self.value();
        components[0].write_bytes_be(&mut buf[0..8]);
        components[1].write_bytes_be(&mut buf[8..16]);
        components[2].write_bytes_be(&mut buf[16..24]);
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_be(&self) -> alloc::vec::Vec<u8> {
        let mut byte_slice = ByteConversion::to_bytes_be(&self.value()[0]);
        byte_slice.extend(ByteConversion::to_bytes_be(&self.value()[1]));
        byte_slice.extend(ByteConversion::to_bytes_be(&self.value()[2]));
        byte_slice
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_le(&self) -> alloc::vec::Vec<u8> {
        let mut byte_slice = ByteConversion::to_bytes_le(&self.value()[0]);
        byte_slice.extend(ByteConversion::to_bytes_le(&self.value()[1]));
        byte_slice.extend(ByteConversion::to_bytes_le(&self.value()[2]));
        byte_slice
    }

    fn from_bytes_be(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const BYTES_PER_FIELD: usize = 8;
        if bytes.len() < BYTES_PER_FIELD * 3 {
            return Err(crate::errors::ByteConversionError::FromBEBytesError);
        }
        let x0 = FieldElement::from_bytes_be(&bytes[0..BYTES_PER_FIELD])?;
        let x1 = FieldElement::from_bytes_be(&bytes[BYTES_PER_FIELD..BYTES_PER_FIELD * 2])?;
        let x2 = FieldElement::from_bytes_be(&bytes[BYTES_PER_FIELD * 2..BYTES_PER_FIELD * 3])?;

        Ok(Self::new([x0, x1, x2]))
    }

    fn from_bytes_le(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const BYTES_PER_FIELD: usize = 8;
        if bytes.len() < BYTES_PER_FIELD * 3 {
            return Err(crate::errors::ByteConversionError::FromLEBytesError);
        }
        let x0 = FieldElement::from_bytes_le(&bytes[0..BYTES_PER_FIELD])?;
        let x1 = FieldElement::from_bytes_le(&bytes[BYTES_PER_FIELD..BYTES_PER_FIELD * 2])?;
        let x2 = FieldElement::from_bytes_le(&bytes[BYTES_PER_FIELD * 2..BYTES_PER_FIELD * 3])?;

        Ok(Self::new([x0, x1, x2]))
    }
}

#[cfg(feature = "alloc")]
impl AsBytes for FieldElement<Degree3GoldilocksExtensionField> {
    fn as_bytes(&self) -> alloc::vec::Vec<u8> {
        self.to_bytes_be()
    }

    // Same 24 bytes as `as_bytes`, staged in a stack buffer so the guest skips
    // the per-element `Vec`; `#[inline(always)]` is what lets the `dyn` sink
    // devirtualize at the call site. Emitting them in one call rather than one
    // per limb keeps it to a single `Digest::update`.
    //
    // The layout is load-bearing beyond this crate: `math-cuda`'s
    // `keccak_leaves_ext3` kernel reads components in order 0,1,2 to match
    // `write_bytes_be`, and CPU/GPU leaf parity depends on the two agreeing.
    #[inline(always)]
    fn stream_bytes(&self, sink: &mut dyn FnMut(&[u8])) {
        let mut buf = [0u8; 24];
        ByteConversion::write_bytes_be(self, &mut buf);
        sink(&buf);
    }
}

impl HasDefaultTranscript for Degree3GoldilocksExtensionField {
    fn sample_field_element_from(mut next_u64: impl FnMut() -> u64) -> FieldElement<Self> {
        // Three base coordinates, each via the base field's rejection sampler
        // (coordinate order 0, 1, 2 — `from_fn` evaluates in index order).
        FieldElement::<Self>::new(core::array::from_fn(|_| {
            GoldilocksField::sample_field_element_from(&mut next_u64)
        }))
    }

    /// The coordinates are Goldilocks and the rejection loop runs per
    /// coordinate, so the predicate is the base field's.
    fn candidate_in_range(candidate: u64) -> bool {
        GoldilocksField::candidate_in_range(candidate)
    }
}

impl ByteConversion for FieldElement<Degree4GoldilocksExtensionField> {
    const BYTE_LEN: usize = 32;

    #[inline(always)]
    fn write_bytes_be(&self, buf: &mut [u8]) {
        debug_assert!(buf.len() >= 32);
        let c = self.value();
        c[0].write_bytes_be(&mut buf[0..8]);
        c[1].write_bytes_be(&mut buf[8..16]);
        c[2].write_bytes_be(&mut buf[16..24]);
        c[3].write_bytes_be(&mut buf[24..32]);
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_be(&self) -> alloc::vec::Vec<u8> {
        let mut out = alloc::vec::Vec::with_capacity(32);
        for c in self.value() {
            out.extend(ByteConversion::to_bytes_be(c));
        }
        out
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_le(&self) -> alloc::vec::Vec<u8> {
        let mut out = alloc::vec::Vec::with_capacity(32);
        for c in self.value() {
            out.extend(ByteConversion::to_bytes_le(c));
        }
        out
    }

    fn from_bytes_be(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 4 {
            return Err(crate::errors::ByteConversionError::FromBEBytesError);
        }
        Ok(Self::new([
            FieldElement::from_bytes_be(&bytes[0..N])?,
            FieldElement::from_bytes_be(&bytes[N..N * 2])?,
            FieldElement::from_bytes_be(&bytes[N * 2..N * 3])?,
            FieldElement::from_bytes_be(&bytes[N * 3..N * 4])?,
        ]))
    }

    fn from_bytes_le(bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        const N: usize = 8;
        if bytes.len() < N * 4 {
            return Err(crate::errors::ByteConversionError::FromLEBytesError);
        }
        Ok(Self::new([
            FieldElement::from_bytes_le(&bytes[0..N])?,
            FieldElement::from_bytes_le(&bytes[N..N * 2])?,
            FieldElement::from_bytes_le(&bytes[N * 2..N * 3])?,
            FieldElement::from_bytes_le(&bytes[N * 3..N * 4])?,
        ]))
    }
}

#[cfg(feature = "alloc")]
impl AsBytes for FieldElement<Degree4GoldilocksExtensionField> {
    fn as_bytes(&self) -> alloc::vec::Vec<u8> {
        self.to_bytes_be()
    }

    #[inline(always)]
    fn stream_bytes(&self, sink: &mut dyn FnMut(&[u8])) {
        let mut buf = [0u8; 32];
        ByteConversion::write_bytes_be(self, &mut buf);
        sink(&buf);
    }
}

impl HasDefaultTranscript for Degree4GoldilocksExtensionField {
    fn sample_field_element_from(mut next_u64: impl FnMut() -> u64) -> FieldElement<Self> {
        // Four base coordinates, each via the base field's rejection sampler,
        // in coordinate order 0, 1, 2, 3 (`from_fn` evaluates in index order).
        FieldElement::<Self>::new(core::array::from_fn(|_| {
            GoldilocksField::sample_field_element_from(&mut next_u64)
        }))
    }

    fn candidate_in_range(candidate: u64) -> bool {
        GoldilocksField::candidate_in_range(candidate)
    }
}

// =====================================================
// HELPER FUNCTIONS
// =====================================================

/// Multiply a field element by 7 (the quadratic non-residue).
/// Wraps the raw u64 implementation for use with FieldElement types.
#[inline(always)]
fn mul_by_7(a: &FpE) -> FpE {
    FpE::from_raw(mul_by_7_raw(*a.value()))
}
