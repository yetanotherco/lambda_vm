//! Field calls for BLS12-381 and BN254: one multiply, add, subtract or invert in the
//! curve's base field `Fp` or in `Fp2 = Fp[u]/(u² + 1)`.
//!
//! ## The calls
//!
//! `ECALL` with `a7` = [`FP381_SYSCALL_NUMBER`] (`−19`, `Fp`) or
//! [`FP2_381_SYSCALL_NUMBER`] (`−20`, `Fp2`) for BLS12-381, or
//! [`FP254_SYSCALL_NUMBER`] (`−21`) / [`FP2_254_SYSCALL_NUMBER`] (`−22`)
//! for BN254:
//! - `a0` (x10): the address the result is written to;
//! - `a1` (x11): the address of `X`, read even for inversion (its value is ignored);
//! - `a2` (x12): the address of `Y`, read;
//! - `a3` (x13): the operation ([`FieldOp`]): 0 multiply, 1 add, 2 subtract, 3 invert Y.
//!
//! An `Fp` value is six little-endian `u64` words for BLS12-381 or four for
//! BN254, in ordinary integer form. An `Fp2` value `c0 + c1·u` stores the
//! components consecutively, `c0` first. Each input may span the full width. Inversion
//! needs Y to be nonzero after componentwise reduction.
//! Every result component is the canonical residue of the field operation.
//!
//! The call reads `X` at the call's timestamp `T`, `Y` at `T + 1`, and writes
//! the result at `T + 2`, so the three places may alias in any way (`X = Y`
//! squares, the result may replace an operand). It changes no register.
//!
//! ## What the table holds
//!
//! For each component the table proves `N = Q·p + D` for multiply/add/subtract,
//! or `(D·Y)ᵢ − [i=0] = Qᵢ·p` for inversion, with `0 ≤ Dᵢ < p`. The latter
//! product uses the same signed integer convolution as multiplication. For
//! operand width w and W=2^w, each signed quotient has magnitude < 33W
//! since p>W/16. This fits the signed w+16-bit representation.
//!
//! ## What the executor refuses
//!
//! A call the table cannot lay out stops the VM with [`FieldRefusal`]. The
//! register and memory buses enforce the access rules, and the product
//! identity enforces the inverse domain:
//! - an address that is not 8-aligned, or an operand whose bytes cross a
//!   `2^32` boundary of its low address word;
//! - an operation outside 0..=3, or inversion of zero modulo p.

// Limb arithmetic reads several arrays at one position: loops over the
// position say so most plainly.
#![allow(clippy::needless_range_loop)]

use crate::vm::memory::GuestMemory;

/// The `Fp` call's number in `a7`: `−19` as a 64-bit two's complement.
pub const FP381_SYSCALL_NUMBER: u64 = u64::MAX - 18;
/// The `Fp2` call's number in `a7`: `−20`.
pub const FP2_381_SYSCALL_NUMBER: u64 = u64::MAX - 19;
/// The BN254 base-field call's number in `a7`: `−21`.
pub const FP254_SYSCALL_NUMBER: u64 = u64::MAX - 20;
/// The BN254 quadratic-extension call's number in `a7`: `−22`.
pub const FP2_254_SYSCALL_NUMBER: u64 = u64::MAX - 21;

/// A 384-bit integer, 64-bit limbs least significant first.
pub type U384 = [u64; 6];

/// BLS12-381's base field modulus `p`.
pub const P: U384 = [
    0xb9fe_ffff_ffff_aaab,
    0x1eab_fffe_b153_ffff,
    0x6730_d2a0_f6b0_f624,
    0x6477_4b84_f385_12bf,
    0x4b1b_a7b6_434b_acd7,
    0x1a01_11ea_397f_e69a,
];

/// BN254's base field modulus, zero-extended to the executor's maximum width.
pub const P254: U384 = [
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
    0,
    0,
];

/// The quotient's top halfword holds its signed top limb plus this offset.
pub const QUOTIENT_TOP_OFFSET: u64 = 1 << 15;

/// Which field a call computes in, ordered by call-table kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Field {
    Fp,
    Fp2,
    Fp254,
    Fp2Bn254,
}

impl Field {
    pub const ALL: [Self; 4] = [Self::Fp, Self::Fp2, Self::Fp254, Self::Fp2Bn254];

    /// The slot for this field in arrays ordered by [`Self::ALL`].
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn components(self) -> usize {
        match self {
            Self::Fp | Self::Fp254 => 1,
            Self::Fp2 | Self::Fp2Bn254 => 2,
        }
    }

    /// The number of 64-bit words per component in the guest ABI.
    pub const fn words(self) -> usize {
        match self {
            Self::Fp | Self::Fp2 => 6,
            Self::Fp254 | Self::Fp2Bn254 => 4,
        }
    }

    pub const fn bytes(self) -> u64 {
        (8 * self.words() * self.components()) as u64
    }

    pub const fn modulus(self) -> &'static U384 {
        match self {
            Self::Fp | Self::Fp2 => &P,
            Self::Fp254 | Self::Fp2Bn254 => &P254,
        }
    }

    pub const fn syscall_number(self) -> u64 {
        match self {
            Self::Fp => FP381_SYSCALL_NUMBER,
            Self::Fp2 => FP2_381_SYSCALL_NUMBER,
            Self::Fp254 => FP254_SYSCALL_NUMBER,
            Self::Fp2Bn254 => FP2_254_SYSCALL_NUMBER,
        }
    }

    pub const fn from_syscall(number: u64) -> Option<Self> {
        match number {
            FP381_SYSCALL_NUMBER => Some(Self::Fp),
            FP2_381_SYSCALL_NUMBER => Some(Self::Fp2),
            FP254_SYSCALL_NUMBER => Some(Self::Fp254),
            FP2_254_SYSCALL_NUMBER => Some(Self::Fp2Bn254),
            _ => None,
        }
    }
}

/// The operation, as `a3` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldOp {
    Mul = 0,
    Add = 1,
    Sub = 2,
    Inv = 3,
}

impl FieldOp {
    pub const ALL: [FieldOp; 4] = [Self::Mul, Self::Add, Self::Sub, Self::Inv];

    /// The operation register's value, if it names one.
    pub fn from_register(value: u64) -> Option<Self> {
        match value {
            0 => Some(FieldOp::Mul),
            1 => Some(FieldOp::Add),
            2 => Some(FieldOp::Sub),
            3 => Some(FieldOp::Inv),
            _ => None,
        }
    }
}

/// Why the executor refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FieldRefusal {
    #[error(
        "field call: operation {0} is none of 0 (multiply), 1 (add), 2 (subtract), 3 (invert Y)"
    )]
    UnknownOp(u64),
    #[error("field inversion requires a nonzero residue")]
    InverseOfZero,
    #[error("field call: the operand at {0:#x} is not 8-aligned")]
    Misaligned(u64),
    #[error("field call: the operand at {0:#x} crosses a 2^32 boundary of its low address word")]
    CrossesBoundary(u64),
    #[error("field call: the doubleword access at {0:#x} failed")]
    Memory(u64),
}

/// A value's components, zero-extended to the maximum width. An `Fp` value
/// leaves the second component zero.
pub type Value = [U384; 2];

/// One call's answer: for each component the residue `D < p` and the signed
/// quotient `Q` from the selected integer identity. For width `w` the table holds
/// `Q + 2^(w+15)` in `w/16 + 1` halfwords, followed here by zeroes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldAnswer {
    pub d: Value,
    pub q: [[u64; 7]; 2],
}

/// The canonical result and the signed quotients of the selected identity.
/// Inversion accepts every Y except zero modulo p, and ignores the value of X.
pub fn field_op(
    field: Field,
    op: FieldOp,
    x: &Value,
    y: &Value,
) -> Result<FieldAnswer, FieldRefusal> {
    let mut answer = FieldAnswer {
        d: [[0; 6]; 2],
        q: [[0; 7]; 2],
    };
    if op == FieldOp::Inv {
        answer.d = inverse(field, y)?;
        for c in 0..field.components() {
            let product = biased_numerator(field, FieldOp::Mul, &answer.d, y, c);
            let mut unit = [0; 13];
            unit[0] = u64::from(c == 0);
            let (q, remainder) = div_rem(field, &sub13(&product, &unit));
            debug_assert_eq!(remainder, [0; 6]);
            answer.q[c] = biased_quotient(field, &q);
        }
        return Ok(answer);
    }
    for c in 0..field.components() {
        let (q, d) = div_rem(field, &biased_numerator(field, op, x, y, c));
        answer.d[c] = d;
        answer.q[c] = biased_quotient(field, &q);
    }
    Ok(answer)
}

/// Compute the witness in ordinary integer form. An extension divisor has
/// inverse (a-bu)/(a²+b²), since -1 is a nonsquare in both base fields.
#[cfg(target_pointer_width = "64")]
fn inverse(field: Field, y: &Value) -> Result<Value, FieldRefusal> {
    use k256::elliptic_curve::bigint::{
        Uint,
        modular::runtime_mod::{DynResidue, DynResidueParams},
    };

    const BN: Uint<4> = Uint::from_words([P254[0], P254[1], P254[2], P254[3]]);
    const BLS: Uint<6> = Uint::from_words(P);
    const BN_PARAMS: DynResidueParams<4> = DynResidueParams::new(&BN);
    const BLS_PARAMS: DynResidueParams<6> = DynResidueParams::new(&BLS);

    fn base<const N: usize>(a: Uint<N>, p: &Uint<N>) -> Result<Value, FieldRefusal> {
        let (inv, exists) = a.inv_odd_mod(p);
        if !bool::from(exists) {
            return Err(FieldRefusal::InverseOfZero);
        }
        let mut d = [[0; 6]; 2];
        d[0][..N].copy_from_slice(inv.as_words());
        Ok(d)
    }

    fn extension<const N: usize>(
        a: Uint<N>,
        b: Uint<N>,
        params: DynResidueParams<N>,
    ) -> Result<Value, FieldRefusal> {
        // Each input is below R = 2^(64N), including unreduced ABI inputs.
        // Multiplication by R² mod p is then below R*p on entry to REDC.
        let a = DynResidue::new(&a, params);
        let b = DynResidue::new(&b, params);
        let (inv, exists) = (a.square() + b.square()).invert();
        if !bool::from(exists) {
            return Err(FieldRefusal::InverseOfZero);
        }
        let mut d = [[0; 6]; 2];
        d[0][..N].copy_from_slice((a * inv).retrieve().as_words());
        d[1][..N].copy_from_slice((b.neg() * inv).retrieve().as_words());
        Ok(d)
    }

    let low = |v: &U384| Uint::from_words([v[0], v[1], v[2], v[3]]);
    match field {
        Field::Fp254 => base(low(&y[0]), &BN),
        Field::Fp => base(Uint::from_words(y[0]), &BLS),
        Field::Fp2Bn254 => extension(low(&y[0]), low(&y[1]), BN_PARAMS),
        Field::Fp2 => extension(Uint::from_words(y[0]), Uint::from_words(y[1]), BLS_PARAMS),
    }
}

#[cfg(not(target_pointer_width = "64"))]
fn inverse(field: Field, y: &Value) -> Result<Value, FieldRefusal> {
    use num_bigint::BigUint;

    let integer = |v: &U384| {
        let bytes: Vec<_> = v[..field.words()]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        BigUint::from_bytes_le(&bytes)
    };
    let p = integer(field.modulus());
    let a = integer(&y[0]) % &p;
    let mut d = [[0; 6]; 2];
    let mut store = |c: usize, value: BigUint| {
        for (word, limb) in d[c].iter_mut().zip(value.iter_u64_digits()) {
            *word = limb;
        }
    };
    if field.components() == 1 {
        store(0, a.modinv(&p).ok_or(FieldRefusal::InverseOfZero)?);
    } else {
        let b = integer(&y[1]) % &p;
        let norm = (&a * &a + &b * &b) % &p;
        let inv = norm.modinv(&p).ok_or(FieldRefusal::InverseOfZero)?;
        store(0, a * &inv % &p);
        store(1, (&p - b) * inv % &p);
    }
    Ok(d)
}

/// The component's numerator plus `p·2^(w+6)` for operand width `w`.
/// Since `|N| < 2^(2w+1)` and `p > 2^(w−4)`, this sum is nonnegative.
fn biased_numerator(field: Field, op: FieldOp, x: &Value, y: &Value, c: usize) -> [u64; 13] {
    let words = field.words();
    let modulus = field.modulus();
    let wide = |v: &U384| {
        let mut out = [0u64; 13];
        out[..words].copy_from_slice(&v[..words]);
        out
    };
    let bias = {
        let mut out = [0u64; 13];
        for i in 0..words {
            out[words + i] |= modulus[i] << 6;
            out[words + i + 1] |= modulus[i] >> 58;
        }
        out
    };
    let mul = |a: usize, b: usize| multiply(&x[a][..words], &y[b][..words]);
    let n = match (op, field.components(), c) {
        (FieldOp::Add, _, _) => add13(&wide(&x[c]), &wide(&y[c])),
        (FieldOp::Sub, _, _) => sub13(&wide(&x[c]), &wide(&y[c])),
        (FieldOp::Inv, _, _) => unreachable!("inversion uses the product D*Y"),
        (FieldOp::Mul, 1, _) => mul(0, 0),
        (FieldOp::Mul, _, 0) => sub13(&mul(0, 0), &mul(1, 1)),
        (FieldOp::Mul, _, _) => add13(&mul(0, 1), &mul(1, 0)),
    };
    add13(&n, &bias)
}

/// Shift the division quotient's bias from `2^(w+6)` to `2^(w+15)`.
fn biased_quotient(field: Field, q: &[u64; 8]) -> [u64; 7] {
    let top = field.words();
    debug_assert!(q[top + 1..].iter().all(|&limb| limb == 0));
    let mut out = [0; 7];
    out[..=top].copy_from_slice(&q[..=top]);
    out[top] += QUOTIENT_TOP_OFFSET - (1 << 6);
    debug_assert_eq!(out[top] >> 16, 0);
    out
}

/// `a + b` mod `2^832`.
fn add13(a: &[u64; 13], b: &[u64; 13]) -> [u64; 13] {
    let mut out = [0u64; 13];
    let mut carry = false;
    for i in 0..13 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(u64::from(carry));
        out[i] = s;
        carry = c1 || c2;
    }
    out
}

/// `a − b` mod `2^832`.
fn sub13(a: &[u64; 13], b: &[u64; 13]) -> [u64; 13] {
    let mut out = [0u64; 13];
    let mut borrow = false;
    for i in 0..13 {
        let (s, b1) = a[i].overflowing_sub(b[i]);
        let (s, b2) = s.overflowing_sub(u64::from(borrow));
        out[i] = s;
        borrow = b1 || b2;
    }
    out
}

/// `a·b`, twelve limbs in thirteen.
pub fn mul_wide(a: &U384, b: &U384) -> [u64; 13] {
    multiply(a, b)
}

fn multiply(a: &[u64], b: &[u64]) -> [u64; 13] {
    let mut out = [0u64; 13];
    for i in 0..a.len() {
        let mut carry = 0u128;
        for j in 0..b.len() {
            let t = u128::from(a[i]) * u128::from(b[j]) + u128::from(out[i + j]) + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    out
}

/// `n / p` and `n mod p` for `n` below `2^829`: schoolbook long division on
/// 64-bit digits (Knuth's algorithm D), `p` shifted to a full top digit.
pub fn div_rem_p(n: &[u64; 13]) -> ([u64; 8], U384) {
    div_rem(Field::Fp, n)
}

fn div_rem(field: Field, n: &[u64; 13]) -> ([u64; 8], U384) {
    match field {
        Field::Fp254 | Field::Fp2Bn254 => div_rem_fixed::<true>(n),
        Field::Fp | Field::Fp2 => div_rem_fixed::<false>(n),
    }
}

fn div_rem_fixed<const BN254: bool>(n: &[u64; 13]) -> ([u64; 8], U384) {
    // Each field has a fixed divisor. Specializing both the width and the
    // modulus lets the compiler normalize its digits at compile time.
    let (words, modulus) = if BN254 { (4, &P254) } else { (6, &P) };
    let last = words - 1;
    let shift = modulus[last].leading_zeros();
    let n_len = 2 * words + 1;
    let mut v = [0u64; 6];
    for i in 0..words {
        v[i] = (modulus[i] << shift)
            | if i > 0 {
                modulus[i - 1] >> (64 - shift)
            } else {
                0
            };
    }
    let mut u = [0u64; 14];
    for i in 0..n_len {
        u[i] = (n[i] << shift) | if i > 0 { n[i - 1] >> (64 - shift) } else { 0 };
    }
    u[n_len] = n[n_len - 1] >> (64 - shift);
    let mut q = [0u64; 8];
    for j in (0..=(n_len - words)).rev() {
        // The digit's estimate from the top two digits, corrected by the third.
        let num = (u128::from(u[j + words]) << 64) | u128::from(u[j + last]);
        let mut qhat = num / u128::from(v[last]);
        let mut rhat = num % u128::from(v[last]);
        while qhat >> 64 != 0
            || qhat * u128::from(v[last - 1]) > ((rhat << 64) | u128::from(u[j + last - 1]))
        {
            qhat -= 1;
            rhat += u128::from(v[last]);
            if rhat >> 64 != 0 {
                break;
            }
        }
        let mut digit = qhat as u64;
        // u[j..=j+words] −= digit·v.
        let mut carry = 0u64;
        let mut borrow = false;
        for i in 0..words {
            let prod = u128::from(digit) * u128::from(v[i]) + u128::from(carry);
            carry = (prod >> 64) as u64;
            let (d, b1) = u[j + i].overflowing_sub(prod as u64);
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            u[j + i] = d;
            borrow = b1 || b2;
        }
        let (d, b1) = u[j + words].overflowing_sub(carry);
        let (d, b2) = d.overflowing_sub(u64::from(borrow));
        u[j + words] = d;
        if b1 || b2 {
            // The estimate was one too large: add the divisor back.
            digit -= 1;
            let mut c = false;
            for i in 0..words {
                let (s, c1) = u[j + i].overflowing_add(v[i]);
                let (s, c2) = s.overflowing_add(u64::from(c));
                u[j + i] = s;
                c = c1 || c2;
            }
            u[j + words] = u[j + words].wrapping_add(u64::from(c));
        }
        q[j] = digit;
    }
    let mut d = [0u64; 6];
    for i in 0..words {
        d[i] = (u[i] >> shift) | (u[i + 1] << (64 - shift));
    }
    (q, d)
}

/// The address rule: each operand 8-aligned, its bytes below one `2^32`
/// boundary of its low address word.
pub fn operands_ok(field: Field, addresses: [u64; 3]) -> Result<(), FieldRefusal> {
    const TOP: u64 = 1 << 32;
    for a in addresses {
        if !a.is_multiple_of(8) {
            return Err(FieldRefusal::Misaligned(a));
        }
        if (a % TOP) + (field.bytes() - 1) >= TOP {
            return Err(FieldRefusal::CrossesBoundary(a));
        }
    }
    Ok(())
}

/// One call's operands (as read) and answer: what the table's row holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldCall {
    pub field: Field,
    pub op: FieldOp,
    pub x: Value,
    pub y: Value,
    pub answer: FieldAnswer,
}

impl FieldCall {
    /// The call `x op y` in `field` with its answer.
    pub fn new(field: Field, op: FieldOp, x: Value, y: Value) -> Result<Self, FieldRefusal> {
        Ok(Self {
            field,
            op,
            x,
            y,
            answer: field_op(field, op, &x, &y)?,
        })
    }
}

/// The call on guest memory: `X` at `x_addr`, `Y` at `y_addr`, the operation
/// register `op`, the result written at `dst_addr`.
pub fn run_call<M: GuestMemory>(
    memory: &mut M,
    field: Field,
    dst_addr: u64,
    x_addr: u64,
    y_addr: u64,
    op: u64,
) -> Result<FieldCall, FieldRefusal> {
    operands_ok(field, [dst_addr, x_addr, y_addr])?;
    let op = FieldOp::from_register(op).ok_or(FieldRefusal::UnknownOp(op))?;
    let width = field.words();
    let words = width * field.components();
    let load = |memory: &M, addr: u64| -> Result<Value, FieldRefusal> {
        let mut v = [[0u64; 6]; 2];
        for i in 0..words {
            let at = addr + 8 * i as u64;
            v[i / width][i % width] = memory
                .load_doubleword(at)
                .map_err(|_| FieldRefusal::Memory(at))?;
        }
        Ok(v)
    };
    let x = load(memory, x_addr)?;
    let y = load(memory, y_addr)?;
    let call = FieldCall::new(field, op, x, y)?;
    for i in 0..words {
        let at = dst_addr + 8 * i as u64;
        memory
            .store_doubleword(at, call.answer.d[i / width][i % width])
            .map_err(|_| FieldRefusal::Memory(at))?;
    }
    Ok(call)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn limb(&mut self) -> u64 {
            let r = self.next();
            match r % 8 {
                0 => 0,
                1 => u64::MAX,
                2 => 1 << (r % 64),
                _ => self.next(),
            }
        }

        fn value(&mut self) -> U384 {
            std::array::from_fn(|_| self.limb())
        }
    }

    fn lt(a: &U384, b: &U384) -> bool {
        for i in (0..6).rev() {
            if a[i] != b[i] {
                return a[i] < b[i];
            }
        }
        false
    }

    /// `q·p + d` in thirteen limbs, by its own schoolbook product.
    fn recompose(modulus: &U384, q: &[u64; 8], d: &U384) -> [u64; 13] {
        let mut out = [0u64; 14];
        for i in 0..8 {
            let mut carry = 0u128;
            for j in 0..6 {
                let t = u128::from(q[i]) * u128::from(modulus[j]) + u128::from(out[i + j]) + carry;
                out[i + j] = t as u64;
                carry = t >> 64;
            }
            out[i + 6] = carry as u64;
        }
        assert_eq!(out[13], 0);
        let mut wide = [0u64; 13];
        wide[..6].copy_from_slice(d);
        let low: [u64; 13] = out[..13].try_into().unwrap();
        add13(&low, &wide)
    }

    #[test]
    fn the_division_is_exact_and_reduced() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut edges: Vec<[u64; 13]> = vec![[0; 13], {
            let mut n = [u64::MAX; 13];
            n[12] = (1 << 61) - 1;
            n
        }];
        for k in 0..6 {
            // p·2^(64k) and its neighbours: quotient digits at their edges.
            let mut n = [0u64; 13];
            n[k..k + 6].copy_from_slice(&P);
            edges.push(n);
            edges.push(sub13(&n, &{
                let mut one = [0u64; 13];
                one[0] = 1;
                one
            }));
        }
        let random = (0..20_000).map(|_| {
            let mut n: [u64; 13] = std::array::from_fn(|_| rng.limb());
            n[12] &= (1 << 61) - 1;
            n
        });
        for n in edges.into_iter().chain(random) {
            let (q, d) = div_rem_p(&n);
            assert!(lt(&d, &P), "the remainder is below p");
            assert_eq!(recompose(&P, &q, &d), n, "q·p + d is the dividend");
        }
    }

    /// The answer's identity over the integers, using the division's
    /// nonnegative bias for both sides.
    fn check(field: Field, op: FieldOp, x: &Value, y: &Value) {
        let a = field_op(field, op, x, y).unwrap();
        let modulus = field.modulus();
        let top = field.words();
        for c in 0..field.components() {
            assert!(lt(&a.d[c], modulus));
            assert_eq!(a.q[c][top] >> 16, 0);
            assert!(a.q[c][top + 1..].iter().all(|&word| word == 0));
            let mut q = [0u64; 8];
            q[..7].copy_from_slice(&a.q[c]);
            q[top] -= QUOTIENT_TOP_OFFSET - (1 << 6);
            assert_eq!(
                recompose(modulus, &q, &a.d[c]),
                biased_numerator(field, op, x, y, c),
                "{field:?} {op:?} component {c}"
            );
        }
    }

    /// Independent integer oracle for the residue and signed quotient of
    /// multiplication and inversion. Include both sides of every multiple of
    /// p in the ABI range, in each component, as well as full-width random words.
    #[test]
    fn all_field_inverses_and_products_match_the_integer_identities() {
        use num_bigint::{BigInt, BigUint};

        fn integer(words: &[u64]) -> BigUint {
            BigUint::from_bytes_le(
                &words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        }
        fn words(n: &BigUint) -> U384 {
            let mut out = [0; 6];
            for (word, digit) in out.iter_mut().zip(n.iter_u64_digits()) {
                *word = digit;
            }
            out
        }

        let mut rng = Rng(0x1fac_ed42_fa27_aeb1);
        for field in Field::ALL {
            let width = field.words();
            let modulus = integer(field.modulus());
            let limit = BigUint::from(1u8) << (64 * width);
            let mut edges = vec![0u8.into(), 1u8.into(), &limit - 1u8];
            let mut multiple = modulus.clone();
            while multiple < limit {
                edges.extend([&multiple - 1u8, multiple.clone(), &multiple + 1u8]);
                multiple += &modulus;
            }
            let mut cases: Vec<Value> = edges
                .iter()
                .flat_map(|a| edges.iter().map(move |b| [words(a), words(b)]))
                .collect();
            cases.extend(
                (0..256).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| rng.next()))),
            );
            let offset = BigInt::from(QUOTIENT_TOP_OFFSET) << (64 * width);
            for (j, y) in cases.iter().enumerate() {
                let x = &cases[(j * 53 + 17) % cases.len()];
                let is_zero = y[..field.components()]
                    .iter()
                    .all(|v| integer(&v[..width]) % &modulus == BigUint::from(0u8));
                for op in [FieldOp::Inv, FieldOp::Mul] {
                    let result = field_op(field, op, x, y);
                    if op == FieldOp::Inv && is_zero {
                        assert_eq!(result, Err(FieldRefusal::InverseOfZero), "{field:?} {j}");
                        continue;
                    }
                    let answer = result.unwrap();
                    let left = if op == FieldOp::Inv { &answer.d } else { x };
                    let component = |v: U384| BigInt::from(integer(&v[..width]));
                    let [a, b] = left.map(component);
                    let [c, d] = y.map(component);
                    let product = if field.components() == 1 {
                        [&a * &c, 0u8.into()]
                    } else {
                        [&a * &c - &b * &d, &a * &d + &b * &c]
                    };
                    for (i, n) in product.iter().enumerate().take(field.components()) {
                        let residue = integer(&answer.d[i]);
                        assert!(residue < modulus);
                        let q = BigInt::from(integer(&answer.q[i])) - &offset;
                        let remainder = if op == FieldOp::Inv {
                            BigInt::from(u8::from(i == 0))
                        } else {
                            BigInt::from(residue)
                        };
                        assert_eq!(
                            q * BigInt::from(modulus.clone()) + remainder,
                            *n,
                            "{field:?} {op:?} case {j} component {i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_three_total_operations_accept_every_operand() {
        let mut rng = Rng(0x243f_6a88_85a3_08d3);
        for field in Field::ALL {
            let max = std::array::from_fn(|i| if i < field.words() { u64::MAX } else { 0 });
            let modulus = *field.modulus();
            let mut pm1 = modulus;
            pm1[0] -= 1;
            let edges = [[0u64; 6], max, modulus, pm1, [1, 0, 0, 0, 0, 0]];
            for op in [FieldOp::Mul, FieldOp::Add, FieldOp::Sub] {
                for a in edges {
                    for b in edges {
                        check(field, op, &[a, b], &[b, a]);
                        check(field, op, &[a, a], &[b, b]);
                    }
                }
                for _ in 0..3_000 {
                    let x = [rng.value(), rng.value()];
                    let y = [rng.value(), rng.value()];
                    check(field, op, &x, &y);
                }
            }
        }
    }

    #[test]
    fn small_values_are_the_field_operations() {
        let v = |n: u64| -> U384 { [n, 0, 0, 0, 0, 0] };
        let d = |field, op, x: Value, y: Value| field_op(field, op, &x, &y).unwrap().d;
        let z = v(0);
        assert_eq!(d(Field::Fp, FieldOp::Mul, [v(6), z], [v(7), z])[0], v(42));
        assert_eq!(d(Field::Fp, FieldOp::Add, [v(6), z], [v(7), z])[0], v(13));
        assert_eq!(d(Field::Fp, FieldOp::Sub, [v(7), z], [v(6), z])[0], v(1));
        // 6 − 7 = p − 1.
        let mut pm1 = P;
        pm1[0] -= 1;
        assert_eq!(d(Field::Fp, FieldOp::Sub, [v(6), z], [v(7), z])[0], pm1);
        // (p − 1)² = 1, and p ≡ 0.
        assert_eq!(d(Field::Fp, FieldOp::Mul, [pm1, z], [pm1, z])[0], v(1));
        assert_eq!(d(Field::Fp, FieldOp::Add, [P, z], [z, z])[0], z);
        // An Fp call leaves the second component alone.
        assert_eq!(d(Field::Fp, FieldOp::Mul, [v(6), v(9)], [v(7), v(9)])[1], z);
        // (1 + 2u)(3 + 4u) = −5 + 10u; u² = −1.
        let got = d(Field::Fp2, FieldOp::Mul, [v(1), v(2)], [v(3), v(4)]);
        let mut pm5 = P;
        pm5[0] -= 5;
        assert_eq!(got, [pm5, v(10)]);
        assert_eq!(
            d(Field::Fp2, FieldOp::Mul, [z, v(1)], [z, v(1)]),
            [pm1, z],
            "u² = −1"
        );
        assert_eq!(
            d(Field::Fp2, FieldOp::Sub, [v(1), v(2)], [v(3), v(1)]),
            [
                {
                    let mut t = P;
                    t[0] -= 2;
                    t
                },
                v(1)
            ]
        );
    }

    /// ★ On an inversion the executor reads `X` and ignores its value: the
    /// answer is the same for any `X` (the inverse of `Y`), `X`'s words are
    /// read and left as they were, and the address rule holds for `X` as for
    /// `Y` and the result (an unaligned `X`, or one whose words cross a `2^32`
    /// boundary, refuses the call with nothing written). The table's
    /// counterpart: `X`'s word messages bind its limbs to memory, and they
    /// enter no identity.
    #[test]
    fn an_inversion_reads_x_and_ignores_its_value() {
        use crate::vm::memory::Memory;
        for field in Field::ALL {
            let (width, words) = (field.words(), field.words() * field.components());
            let filled = |w: &dyn Fn(usize) -> u64| -> Value {
                let mut v = [[0u64; 6]; 2];
                for i in 0..words {
                    v[i / width][i % width] = w(i);
                }
                v
            };
            let store = |m: &mut Memory, addr: u64, v: &Value| {
                for i in 0..words {
                    m.store_doubleword(addr + 8 * i as u64, v[i / width][i % width])
                        .unwrap();
                }
            };
            let load = |m: &Memory, addr: u64| -> Value {
                filled(&|i| m.load_doubleword(addr + 8 * i as u64).unwrap())
            };
            let y = filled(&|i| 3 + 2 * i as u64);
            let want = field_op(field, FieldOp::Inv, &[[0; 6]; 2], &y).unwrap().d;
            for x in [
                filled(&|_| 0),
                filled(&|_| u64::MAX),
                filled(&|i| 0x9e37_79b9_7f4a_7c15u64.rotate_left(i as u32)),
            ] {
                let mut m = Memory::default();
                store(&mut m, 0x1000, &x);
                store(&mut m, 0x2000, &y);
                let call = run_call(&mut m, field, 0x3000, 0x1000, 0x2000, 3).unwrap();
                assert_eq!(call.x, x, "{field:?}: X as read");
                assert_eq!(call.answer.d, want, "{field:?}: the inverse of Y");
                assert_eq!(load(&m, 0x3000), want, "{field:?}: written");
                assert_eq!(load(&m, 0x1000), x, "{field:?}: X left as it was");
            }
            let edge = (1u64 << 32) - field.bytes() + 8;
            for (x_addr, refusal) in [
                (0x1004, FieldRefusal::Misaligned(0x1004)),
                (edge, FieldRefusal::CrossesBoundary(edge)),
            ] {
                let mut m = Memory::default();
                store(&mut m, 0x2000, &y);
                let before = load(&m, 0x3000);
                assert_eq!(
                    run_call(&mut m, field, 0x3000, x_addr, 0x2000, 3),
                    Err(refusal),
                    "{field:?}"
                );
                assert_eq!(load(&m, 0x3000), before, "{field:?}: nothing written");
            }
        }
    }

    #[test]
    fn the_address_rule() {
        assert_eq!(P, lambda_vm_syscalls::fp381::P);
        assert_eq!(P254[..4], lambda_vm_syscalls::fp254::P254);
        assert_eq!(operands_ok(Field::Fp, [0x1000, 0x2000, 0x3000]), Ok(()));
        assert_eq!(
            operands_ok(Field::Fp, [0x1000, 0x2004, 0x3000]),
            Err(FieldRefusal::Misaligned(0x2004))
        );
        let edge = (1u64 << 32) - 48;
        assert_eq!(operands_ok(Field::Fp, [edge, edge, edge]), Ok(()));
        assert_eq!(
            operands_ok(Field::Fp2, [0x1000, edge, 0x3000]),
            Err(FieldRefusal::CrossesBoundary(edge))
        );
        assert_eq!(
            operands_ok(Field::Fp, [0x1000, 0x2000, edge + 8]),
            Err(FieldRefusal::CrossesBoundary(edge + 8))
        );
        for field in Field::ALL {
            let edge = (1u64 << 32) - field.bytes();
            assert_eq!(operands_ok(field, [edge; 3]), Ok(()));
            assert_eq!(
                operands_ok(field, [edge, edge + 8, edge]),
                Err(FieldRefusal::CrossesBoundary(edge + 8))
            );
            assert_eq!(Field::from_syscall(field.syscall_number()), Some(field));
        }
        assert_eq!(FieldOp::from_register(3), Some(FieldOp::Inv));
        assert_eq!(FieldOp::from_register(4), None);
        for field in Field::ALL {
            let zero = [[0; 6]; 2];
            let mut y = zero;
            for c in 0..field.components() {
                y[c] = *field.modulus();
                assert_eq!(
                    field_op(field, FieldOp::Inv, &zero, &y),
                    Err(FieldRefusal::InverseOfZero)
                );
                y[c] = [0; 6];
            }
            assert_eq!(
                field_op(field, FieldOp::Inv, &zero, &zero),
                Err(FieldRefusal::InverseOfZero)
            );
        }
    }
}

#[cfg(test)]
mod bn254_inverse_tests {
    use super::*;
    use num_bigint::BigUint;

    fn big(v: &U384) -> BigUint {
        let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
        BigUint::from_bytes_le(&bytes)
    }

    fn words(y: &BigUint) -> U384 {
        let mut v = [0u64; 6];
        for (i, chunk) in y.to_bytes_le().chunks(8).enumerate() {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            v[i] = u64::from_le_bytes(b);
        }
        v
    }

    /// The four-word BN254 inverse agrees with the big-integer one on reduced
    /// and unreduced operands (the ABI passes any four words), and refuses
    /// every multiple of the modulus.
    #[test]
    fn the_four_word_bn254_inverse_matches_the_big_integer_inverse() {
        let p = big(&P254);
        let mut cases: Vec<BigUint> = vec![
            0u32.into(),
            1u32.into(),
            2u32.into(),
            &p - 1u32,
            p.clone(),
            &p + 1u32,
            &p + &p - 1u32,
            &p + &p,
            (BigUint::from(1u32) << 256) - 1u32,
        ];
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..256 {
            let mut w = [0u64; 6];
            for x in w.iter_mut().take(4) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *x = s;
            }
            cases.push(big(&w));
        }
        for y in cases {
            let got = inverse(Field::Fp254, &[words(&y), [0; 6]]);
            let reduced = &y % &p;
            if reduced == BigUint::from(0u32) {
                assert!(got.is_err(), "y = {y:x} is a multiple of p");
                continue;
            }
            let expected = reduced.modpow(&(&p - 2u32), &p);
            let got = got.expect("an inverse");
            assert_eq!(big(&got[0]), expected, "y = {y:x}");
            assert_eq!(got[1], [0; 6], "y = {y:x}: the second coordinate is zero");
        }
    }
}
