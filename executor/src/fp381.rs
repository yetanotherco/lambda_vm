//! The BLS12-381 field calls: one multiply, add or subtract a call, in the
//! curve's base field `Fp` or in `Fp2 = Fp[u]/(u² + 1)`.
//!
//! ## The calls
//!
//! `ECALL` with `a7` = [`FP381_SYSCALL_NUMBER`] (`−19`, `Fp`) or
//! [`FP2_381_SYSCALL_NUMBER`] (`−20`, `Fp2`):
//! - `a0` (x10): the address the result is written to;
//! - `a1` (x11): the address of `X`, read;
//! - `a2` (x12): the address of `Y`, read;
//! - `a3` (x13): the operation ([`FieldOp`]): 0 multiply, 1 add, 2 subtract.
//!
//! An `Fp` value is six little-endian `u64` words, the integer's 64-bit limbs
//! least significant first (no Montgomery form). An `Fp2` value `c0 + c1·u`
//! is twelve words, `c0` then `c1`. `X` and `Y` may be any 384-bit integers
//! (each component of them, for `Fp2`); the result is the one residue below
//! the modulus [`P`]: `X·Y`, `X + Y` or `X − Y` mod `p`, and for `Fp2`
//! `(x0·y0 − x1·y1) + (x0·y1 + x1·y0)·u` or the component sums or
//! differences.
//!
//! The call reads `X` at the call's timestamp `T`, `Y` at `T + 1`, and writes
//! the result at `T + 2`, so the three places may alias in any way (`X = Y`
//! squares, the result may replace an operand). It changes no register.
//!
//! ## What the table holds
//!
//! For each component the table proves `N = Q·p + D` over the integers with
//! `0 ≤ D < p`, `N` the operation's numerator and `Q` a signed quotient
//! ([`FieldAnswer::q`]). `|N| < 2^769` for any operands, so `|Q| < 2^389`
//! always fits: no operand value is refused.
//!
//! ## What the executor refuses
//!
//! A call the table cannot lay out stops the VM with [`FieldRefusal`]; each
//! is a completeness rule the guest's wrapper keeps, and none is what a
//! proof's soundness rests on:
//! - an address that is not 8-aligned, or an operand whose bytes cross a
//!   `2^32` boundary of its low address word;
//! - an operation other than 0, 1, 2.

// Limb arithmetic reads several arrays at one position: loops over the
// position say so most plainly.
#![allow(clippy::needless_range_loop)]

use crate::vm::memory::GuestMemory;

/// The `Fp` call's number in `a7`: `−19` as a 64-bit two's complement.
pub const FP381_SYSCALL_NUMBER: u64 = u64::MAX - 18;
/// The `Fp2` call's number in `a7`: `−20`.
pub const FP2_381_SYSCALL_NUMBER: u64 = u64::MAX - 19;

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

/// The 16-bit limbs of the quotient the table holds.
pub const QUOTIENT_LIMBS: usize = 25;
/// The quotient's top limb holds `Q`'s top limb plus this (`Q` is signed).
pub const QUOTIENT_TOP_OFFSET: u64 = 1 << 15;

/// Which field a call computes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Field {
    Fp,
    Fp2,
}

impl Field {
    pub const ALL: [Field; 2] = [Field::Fp, Field::Fp2];

    /// The `Fp` components of a value: 1 or 2.
    pub const fn components(self) -> usize {
        match self {
            Field::Fp => 1,
            Field::Fp2 => 2,
        }
    }

    /// The bytes of a value.
    pub const fn bytes(self) -> u64 {
        48 * self.components() as u64
    }

    /// The call's number in `a7`.
    pub const fn syscall_number(self) -> u64 {
        match self {
            Field::Fp => FP381_SYSCALL_NUMBER,
            Field::Fp2 => FP2_381_SYSCALL_NUMBER,
        }
    }
}

/// The operation, as `a3` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldOp {
    Mul = 0,
    Add = 1,
    Sub = 2,
}

impl FieldOp {
    pub const ALL: [FieldOp; 3] = [FieldOp::Mul, FieldOp::Add, FieldOp::Sub];

    /// The operation register's value, if it names one.
    pub fn from_register(value: u64) -> Option<Self> {
        match value {
            0 => Some(FieldOp::Mul),
            1 => Some(FieldOp::Add),
            2 => Some(FieldOp::Sub),
            _ => None,
        }
    }
}

/// Why the executor refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FieldRefusal {
    #[error("FP381: operation {0} is none of 0 (multiply), 1 (add), 2 (subtract)")]
    UnknownOp(u64),
    #[error("FP381: the operand at {0:#x} is not 8-aligned")]
    Misaligned(u64),
    #[error("FP381: the operand at {0:#x} crosses a 2^32 boundary of its low address word")]
    CrossesBoundary(u64),
    #[error("FP381: the doubleword access at {0:#x} failed")]
    Memory(u64),
}

/// A value's components; an `Fp` value leaves the second zero.
pub type Value = [U384; 2];

/// One call's answer: for each component the residue `D < p` and the signed
/// quotient `Q` with `N = Q·p + D`, held as `Q + 2^399` (seven limbs, below
/// `2^400`): its 25 16-bit limbs are the table's, the top one offset by
/// [`QUOTIENT_TOP_OFFSET`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldAnswer {
    pub d: Value,
    pub q: [[u64; 7]; 2],
}

/// `x op y` in `field`: the residues and the quotients the table holds. Any
/// operands; an `Fp` call reads and answers the first component only.
pub fn field_op(field: Field, op: FieldOp, x: &Value, y: &Value) -> FieldAnswer {
    let mut answer = FieldAnswer {
        d: [[0; 6]; 2],
        q: [[0; 7]; 2],
    };
    for c in 0..field.components() {
        let (q, d) = div_rem_p(&biased_numerator(field, op, x, y, c));
        answer.d[c] = d;
        answer.q[c] = biased_quotient(&q);
    }
    answer
}

/// The shift of the bias that keeps a numerator non-negative: `N + p·2^390`.
const BIAS_SHIFT: usize = 390;

/// Component `c`'s numerator plus `p·2^390`, thirteen limbs: non-negative
/// and below `2^772`, since `|N| < 2^769 < p·2^390`.
fn biased_numerator(field: Field, op: FieldOp, x: &Value, y: &Value, c: usize) -> [u64; 13] {
    let wide = |v: &U384| {
        let mut out = [0u64; 13];
        out[..6].copy_from_slice(v);
        out
    };
    let bias = {
        let mut out = [0u64; 13];
        let (limb, bit) = (BIAS_SHIFT / 64, BIAS_SHIFT % 64);
        for i in 0..6 {
            out[limb + i] |= P[i] << bit;
            out[limb + i + 1] |= P[i] >> (64 - bit);
        }
        out
    };
    let n = match (op, field, c) {
        (FieldOp::Add, _, _) => add13(&wide(&x[c]), &wide(&y[c])),
        (FieldOp::Sub, _, _) => sub13(&wide(&x[c]), &wide(&y[c])),
        (FieldOp::Mul, Field::Fp, _) => mul_wide(&x[0], &y[0]),
        (FieldOp::Mul, Field::Fp2, 0) => sub13(&mul_wide(&x[0], &y[0]), &mul_wide(&x[1], &y[1])),
        (FieldOp::Mul, Field::Fp2, _) => add13(&mul_wide(&x[0], &y[1]), &mul_wide(&x[1], &y[0])),
    };
    add13(&n, &bias)
}

/// The table's quotient from `(N + p·2^390) / p`: minus `2^390` is `Q`, plus
/// `2^399` is what the limbs hold.
fn biased_quotient(q: &[u64; 8]) -> [u64; 7] {
    debug_assert_eq!(q[7], 0, "the quotient is below 2^392");
    let mut out = [q[0], q[1], q[2], q[3], q[4], q[5], q[6]];
    // 2^399 − 2^390 = 511·2^390, wholly inside limb 6 (bits 384..448).
    out[6] = out[6].wrapping_add(511 << (BIAS_SHIFT - 384));
    debug_assert_eq!(out[6] >> 16, 0, "the biased quotient is below 2^400");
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
    let mut out = [0u64; 13];
    for i in 0..6 {
        let mut carry = 0u128;
        for j in 0..6 {
            let t = u128::from(a[i]) * u128::from(b[j]) + u128::from(out[i + j]) + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + 6] = carry as u64;
    }
    out
}

/// `n / p` and `n mod p` for `n` below `2^829`: schoolbook long division on
/// 64-bit digits (Knuth's algorithm D), `p` shifted to a full top digit.
pub fn div_rem_p(n: &[u64; 13]) -> ([u64; 8], U384) {
    const S: u32 = P[5].leading_zeros();
    const _: () = assert!(S == 3);
    let mut v = [0u64; 6];
    for i in 0..6 {
        v[i] = (P[i] << S) | if i > 0 { P[i - 1] >> (64 - S) } else { 0 };
    }
    let mut u = [0u64; 14];
    for i in 0..13 {
        u[i] = (n[i] << S) | if i > 0 { n[i - 1] >> (64 - S) } else { 0 };
    }
    u[13] = n[12] >> (64 - S);
    let mut q = [0u64; 8];
    for j in (0..8).rev() {
        // The digit's estimate from the top two digits, corrected by the third.
        let num = (u128::from(u[j + 6]) << 64) | u128::from(u[j + 5]);
        let mut qhat = num / u128::from(v[5]);
        let mut rhat = num % u128::from(v[5]);
        while qhat >> 64 != 0 || qhat * u128::from(v[4]) > ((rhat << 64) | u128::from(u[j + 4])) {
            qhat -= 1;
            rhat += u128::from(v[5]);
            if rhat >> 64 != 0 {
                break;
            }
        }
        let mut digit = qhat as u64;
        // u[j..j+7] −= digit·v.
        let mut carry = 0u64;
        let mut borrow = false;
        for i in 0..6 {
            let prod = u128::from(digit) * u128::from(v[i]) + u128::from(carry);
            carry = (prod >> 64) as u64;
            let (d, b1) = u[j + i].overflowing_sub(prod as u64);
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            u[j + i] = d;
            borrow = b1 || b2;
        }
        let (d, b1) = u[j + 6].overflowing_sub(carry);
        let (d, b2) = d.overflowing_sub(u64::from(borrow));
        u[j + 6] = d;
        if b1 || b2 {
            // The estimate was one too large: add the divisor back.
            digit -= 1;
            let mut c = false;
            for i in 0..6 {
                let (s, c1) = u[j + i].overflowing_add(v[i]);
                let (s, c2) = s.overflowing_add(u64::from(c));
                u[j + i] = s;
                c = c1 || c2;
            }
            u[j + 6] = u[j + 6].wrapping_add(u64::from(c));
        }
        q[j] = digit;
    }
    let mut d = [0u64; 6];
    for i in 0..6 {
        d[i] = (u[i] >> S) | (u[i + 1] << (64 - S));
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
    pub fn new(field: Field, op: FieldOp, x: Value, y: Value) -> Self {
        Self {
            field,
            op,
            x,
            y,
            answer: field_op(field, op, &x, &y),
        }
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
    let components = field.components();
    let load = |memory: &M, addr: u64| -> Result<Value, FieldRefusal> {
        let mut v = [[0u64; 6]; 2];
        for i in 0..6 * components {
            let at = addr + 8 * i as u64;
            v[i / 6][i % 6] = memory
                .load_doubleword(at)
                .map_err(|_| FieldRefusal::Memory(at))?;
        }
        Ok(v)
    };
    let x = load(memory, x_addr)?;
    let y = load(memory, y_addr)?;
    let call = FieldCall::new(field, op, x, y);
    for i in 0..6 * components {
        let at = dst_addr + 8 * i as u64;
        memory
            .store_doubleword(at, call.answer.d[i / 6][i % 6])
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
    fn recompose(q: &[u64; 8], d: &U384) -> [u64; 13] {
        let mut out = [0u64; 14];
        for i in 0..8 {
            let mut carry = 0u128;
            for j in 0..6 {
                let t = u128::from(q[i]) * u128::from(P[j]) + u128::from(out[i + j]) + carry;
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
            assert_eq!(recompose(&q, &d), n, "q·p + d is the dividend");
        }
    }

    /// The answer's identity over the integers, on the biased forms:
    /// `N + p·2^390 = (Qb − 2^399 + 2^390)·p + D`.
    fn check(field: Field, op: FieldOp, x: &Value, y: &Value) {
        let a = field_op(field, op, x, y);
        for c in 0..field.components() {
            assert!(lt(&a.d[c], &P));
            assert_eq!(a.q[c][6] >> 16, 0, "25 limbs");
            let mut q = [0u64; 8];
            q[..7].copy_from_slice(&a.q[c]);
            q[6] -= 511 << 6;
            assert_eq!(
                recompose(&q, &a.d[c]),
                biased_numerator(field, op, x, y, c),
                "{field:?} {op:?} component {c}"
            );
        }
    }

    #[test]
    fn every_operand_has_an_answer() {
        let mut rng = Rng(0x243f_6a88_85a3_08d3);
        let max = [u64::MAX; 6];
        let pm1 = {
            let mut v = P;
            v[0] -= 1;
            v
        };
        let edges = [[0u64; 6], max, P, pm1, [1, 0, 0, 0, 0, 0]];
        for field in Field::ALL {
            for op in FieldOp::ALL {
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
        let d = |field, op, x: Value, y: Value| field_op(field, op, &x, &y).d;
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

    #[test]
    fn the_address_rule() {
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
        assert_eq!(FieldOp::from_register(3), None);
    }
}
