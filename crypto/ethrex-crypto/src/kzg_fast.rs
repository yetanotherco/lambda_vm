//! KZG point evaluation (EIP-4844, precompile `0x0a`) on the VM's BLS12-381
//! field calls: the same check as [`crate::kzg::verify_kzg_proof`], written
//! for the purpose.
//!
//! Every field operation is one call (`lambda_vm_syscalls::fp381`): a
//! multiply, add, subtract or invert in the base field `Fp` or in `Fp2`, proven by
//! the FP381 and FP2_381 tables. Square roots use a fixed exponent, and the guest computes the final exponentiation.
//!
//! What is checked, for a commitment `C`, a proof `π` and scalars `z`, `y`:
//! 1. `z` and `y` are below the group order `r`; `C` and `π` are compressed
//!    G1 points (the ZCash encoding the specs use): the compression flag set,
//!    infinity only as `0xc0` then zeros, else a canonical `x` of a curve
//!    point whose `y` the sort flag selects, in the order-`r` subgroup
//!    (`(β·x, y) = −[x²](x, y)`, computed exactly for every curve point).
//! 2. `e(P1, −G2)·e(π, [τ]G2) = 1` for `P1 = C − [y]G1 + [z]π`: the specs'
//!    equation with the scalar moved into G1. With `π` at infinity it holds
//!    iff `P1` is at infinity; with `P1` at infinity and `π` not, never (the
//!    pairing is non-degenerate on its two prime-order groups). Otherwise both
//!    pairs run one Miller loop.
//!
//! The two G2 points are constants, so each of the loop's 68 lines is a
//! constant pair `(A, B)` with value `A + B·x_P·w² + y_P·w³` at an affine
//! `P = (x_P, y_P)` ([`consts`]): the line through the points' images, times
//! `w³`, which the final exponentiation kills (as it kills `Z³` for the
//! Jacobian `P1`: both lie in proper subfields). `Fp12` is six `Fp2`
//! coefficients over `w`, `w^6 = ξ = 1 + u`.
//!
//! The final exponentiation raises to `(p^6 − 1)(p² + 1)`, then to
//! `(x − 1)²(x + p)(x² + p² − 1) + 3 = 3·(p⁴ − p² + 1)/r`; cubing permutes
//! the order-`r` subgroup, so the result is 1 iff the pairing product is.
//!
//! ## Memory
//!
//! A field call takes an operand only inside one `2^32` window of its low
//! address word. Every operand here lives in one work area ([`Work`]) or in
//! the constants ([`consts::K`]); the entry checks both objects once and
//! answers `None` (the caller then runs the software check) if either
//! straddles a window, so no call the VM refuses is ever made.

// Limb and coefficient arithmetic reads several arrays at one position.
#![allow(clippy::needless_range_loop)]

#[rustfmt::skip]
mod consts;

use consts::{HALF_P, K, R};
pub(crate) use consts::{P, SQRT_EXP, X_ABS, X_SQUARED};
use ethrex_crypto::CryptoError;

/// An element of the base field: six little-endian limbs of the integer.
pub(crate) type Fp = [u64; 6];
/// `c0 + c1·u`.
pub(crate) type Fp2 = [Fp; 2];
/// Six coefficients over `w`.
pub(crate) type Fp12 = [Fp2; 6];

const MUL: u64 = 0;
const ADD: u64 = 1;
const SUB: u64 = 2;
const INV: u64 = 3;

// =========================================================================
// The calls
// =========================================================================
//
// The helpers below take raw pointers and are not `unsafe fn`: every pointer
// this module hands them points into the verify's [`Work`] or into
// [`consts::K`], both alive for the whole verify, and each helper says which
// of its places may alias. Pointer offsets use `wrapping_add` inside those
// objects.

#[cfg(target_arch = "riscv64")]
use lambda_vm_syscalls::fp381::{fp2_raw, fp_raw};
#[cfg(not(target_arch = "riscv64"))]
use model::{fp2_raw, fp_raw};

/// The calls in software, for the host (tests): arkworks' field on the same
/// limbs, counting calls.
#[cfg(not(target_arch = "riscv64"))]
pub(crate) mod model {
    use super::{Fp, Fp2};
    use ark_bls12_381::Fq;
    use ark_ff::PrimeField;
    use std::cell::Cell;

    thread_local! {
        /// Calls made on this thread: base field, quadratic extension.
        pub(crate) static CALLS: Cell<[u64; 2]> = const { Cell::new([0, 0]) };
    }

    fn load(v: &Fp) -> Fq {
        let mut bytes = [0u8; 48];
        for (i, limb) in v.iter().enumerate() {
            bytes[8 * i..8 * i + 8].copy_from_slice(&limb.to_le_bytes());
        }
        Fq::from_le_bytes_mod_order(&bytes)
    }

    fn op(x: Fq, y: Fq, op: u64) -> Fq {
        match op {
            0 => x * y,
            1 => x + y,
            2 => x - y,
            super::INV => ark_ff::Field::inverse(&y).expect("inverse of zero"),
            _ => panic!("operation {op}"),
        }
    }

    pub(crate) unsafe fn fp_raw(dst: *mut Fp, x: *const Fp, y: *const Fp, o: u64) {
        CALLS.with(|c| c.set([c.get()[0] + 1, c.get()[1]]));
        let (x, y) = unsafe { (load(&*x), load(&*y)) };
        unsafe { *dst = op(x, y, o).into_bigint().0 };
    }

    pub(crate) unsafe fn fp2_raw(dst: *mut Fp2, x: *const Fp2, y: *const Fp2, o: u64) {
        CALLS.with(|c| c.set([c.get()[0], c.get()[1] + 1]));
        let (x, y) = unsafe { (*x, *y) };
        let (x0, x1, y0, y1) = (load(&x[0]), load(&x[1]), load(&y[0]), load(&y[1]));
        let d = if o == super::INV {
            use ark_bls12_381::Fq2;
            let q = ark_ff::Field::inverse(&Fq2::new(y0, y1)).expect("inverse of zero");
            [q.c0, q.c1]
        } else if o == 0 {
            [x0 * y0 - x1 * y1, x0 * y1 + x1 * y0]
        } else {
            [op(x0, y0, o), op(x1, y1, o)]
        };
        unsafe { *dst = [d[0].into_bigint().0, d[1].into_bigint().0] };
    }
}

/// `*d = x·y` in the base field; the three may alias.
#[inline(always)]
fn m1(d: *mut Fp, x: *const Fp, y: *const Fp) {
    unsafe { fp_raw(d, x, y, MUL) }
}

#[inline(always)]
fn a1(d: *mut Fp, x: *const Fp, y: *const Fp) {
    unsafe { fp_raw(d, x, y, ADD) }
}

#[inline(always)]
fn s1(d: *mut Fp, x: *const Fp, y: *const Fp) {
    unsafe { fp_raw(d, x, y, SUB) }
}

/// `*d = x·y` in `Fp2`; the three may alias.
#[inline(always)]
fn m2(d: *mut Fp2, x: *const Fp2, y: *const Fp2) {
    unsafe { fp2_raw(d, x, y, MUL) }
}

#[inline(always)]
fn a2(d: *mut Fp2, x: *const Fp2, y: *const Fp2) {
    unsafe { fp2_raw(d, x, y, ADD) }
}

#[inline(always)]
fn s2(d: *mut Fp2, x: *const Fp2, y: *const Fp2) {
    unsafe { fp2_raw(d, x, y, SUB) }
}

/// The value at `p` (a result of a call: below the modulus).
#[inline(always)]
fn get(p: *const Fp) -> Fp {
    unsafe { *p }
}

#[inline(always)]
fn is_zero(p: *const Fp) -> bool {
    let v = get(p);
    (v[0] | v[1] | v[2] | v[3] | v[4] | v[5]) == 0
}

#[inline(always)]
fn zero1() -> *const Fp {
    K.zero.as_ptr()
}

#[inline(always)]
fn one1() -> *const Fp {
    K.one.as_ptr()
}

/// `a < b` as integers.
fn less(a: &[u64], b: &[u64]) -> bool {
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

// =========================================================================
// The work area
// =========================================================================

const FP_SLOTS: usize = 40;
const FP2_SLOTS: usize = 48;
const FP12_SLOTS: usize = 10;

/// Every value a call reads or writes that is not a constant.
#[repr(C, align(8))]
struct Work {
    fp: [Fp; FP_SLOTS],
    fp2: [Fp2; FP2_SLOTS],
    fp12: [Fp12; FP12_SLOTS],
}

impl Work {
    fn new() -> Self {
        Self {
            fp: [[0; 6]; FP_SLOTS],
            fp2: [[[0; 6]; 2]; FP2_SLOTS],
            fp12: [[[[0; 6]; 2]; 6]; FP12_SLOTS],
        }
    }
    fn fits(&self) -> bool {
        within_one_window(
            core::ptr::from_ref(self) as u64,
            core::mem::size_of::<Work>() as u64,
        ) && within_one_window(
            &raw const K as u64,
            core::mem::size_of::<consts::Consts>() as u64,
        )
    }
}

pub(crate) fn decode_root(bytes: &[u8; crate::pairing_advice::PAYLOAD_LEN]) -> Option<Fp12> {
    let mut root = [K.zero; 6];
    for (field, bytes) in root
        .as_flattened_mut()
        .iter_mut()
        .zip(bytes.chunks_exact(48))
    {
        *field = crate::pairing_advice::decode_field(bytes, &P)?;
    }
    (root != [K.zero; 6]).then_some(root)
}

/// Run the variable-G2 check. Restore each running point from its affine input
/// before retrying a failed witness.
pub(crate) fn multi_pairing<T>(
    pairs: &mut [T],
    root: Option<&Fp12>,
    mut line: impl FnMut(&mut T, bool) -> [Fp2; 3],
    reset: impl Fn(&mut T),
) -> Option<bool> {
    let mut work = Work::new();
    if !work.fits() {
        return None;
    }
    if let Some(root) = root {
        work.fp12[9] = *root;
        let f = multi_miller(&mut work, pairs, &mut line, true);
        if accepts_root(&mut work, f) {
            return Some(true);
        }
        for pair in &mut *pairs {
            reset(pair);
        }
    }
    let f = multi_miller(&mut work, pairs, line, false);
    Some(finish_miller(&mut work, f, 0))
}

/// `line` returns the three coefficients in powers 0, 2 and 3 of w.
/// Return which of the first two Fp12 slots holds the unconjugated product.
fn multi_miller<T>(
    work: &mut Work,
    pairs: &mut [T],
    mut line: impl FnMut(&mut T, bool) -> [Fp2; 3],
    seeded: bool,
) -> usize {
    work.fp12[0] = if seeded {
        work.fp12[9]
    } else {
        [K.one, K.zero, K.zero, K.zero, K.zero, K.zero]
    };
    let slots = work.fp12.as_mut_ptr();
    let buf = |i: usize| slots.wrapping_add(i).cast::<Fp2>();
    let root = buf(9);
    let (mut f, mut dst) = (buf(0), buf(1));
    let s = work.fp2.as_mut_ptr();
    let t = s.wrapping_add(4);
    for i in (0..63).rev() {
        if seeded || i != 62 {
            sqr12(dst, f, t);
            core::mem::swap(&mut f, &mut dst);
        }
        let bit = (X_ABS >> i) & 1;
        for pair in &mut *pairs {
            for add in 0..=bit {
                let coeffs = line(pair, add != 0);
                // Keep the scratch accesses on the same raw pointer throughout.
                unsafe { s.cast::<[Fp2; 3]>().write(coeffs) };
                m2(s.wrapping_add(3), s.wrapping_add(2), xi());
                mul_line(
                    dst,
                    f,
                    s,
                    s.wrapping_add(1),
                    s.wrapping_add(2),
                    s.wrapping_add(3),
                    t,
                );
                core::mem::swap(&mut f, &mut dst);
            }
        }
        if seeded && bit != 0 {
            mul12(dst, f, root, t);
            core::mem::swap(&mut f, &mut dst);
        }
    }
    usize::from(f == buf(1))
}

#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub(crate) fn raw_multi_pairing<T>(
    pairs: &mut [T],
    line: impl FnMut(&mut T, bool) -> [Fp2; 3],
    root: Option<&Fp12>,
) -> Fp12 {
    let mut work = Work::new();
    if let Some(root) = root {
        work.fp12[9] = *root;
    }
    let f = multi_miller(&mut work, pairs, line, root.is_some());
    work.fp12[f]
}

fn accepts_root(work: &mut Work, f: usize) -> bool {
    let slots = work.fp12.as_mut_ptr();
    let buf = |i: usize| slots.wrapping_add(i).cast::<Fp2>();
    // F·c^(|x|+p), before the negative-seed conjugation.
    frob12(buf(2), buf(9));
    let dst = 1 - f;
    mul12(buf(dst), buf(f), buf(2), work.fp2.as_mut_ptr());
    is_nonzero_sextic(&work.fp12[dst])
}

fn is_nonzero_sextic(f: &Fp12) -> bool {
    let [a, b, c, d, e, g] = *f;
    b == K.zero && d == K.zero && g == K.zero && (a != K.zero || c != K.zero || e != K.zero)
}

fn finish_miller(work: &mut Work, f: usize, scratch_offset: usize) -> bool {
    let slots = work.fp12.as_mut_ptr();
    let buf = |i: usize| slots.wrapping_add(i).cast::<Fp2>();
    let f = buf(f);
    conj12(f);
    let ws = [buf(2), buf(3), buf(4), buf(5), buf(6), buf(7), buf(8)];
    is_one12(final_exponentiation(
        f,
        ws,
        work.fp2.as_mut_ptr().wrapping_add(scratch_offset),
    ))
}

/// Whether the `len` bytes at `address` stay inside one `2^32` window of the
/// address's low word (the calls' operand rule).
fn within_one_window(address: u64, len: u64) -> bool {
    const TOP: u64 = 1 << 32;
    len <= TOP && (address & (TOP - 1)) + len <= TOP
}

// =========================================================================
// The base field: powers
// =========================================================================

/// `*d = a^e`, `e` nonzero, by 4-bit windows; `tab` is 16 free slots. `d` may
/// be `a`.
fn pow(d: *mut Fp, a: *const Fp, e: &Fp, tab: *mut Fp) {
    a1(tab.wrapping_add(1), a, zero1());
    for i in 2..16 {
        m1(
            tab.wrapping_add(i),
            tab.wrapping_add(i - 1),
            tab.wrapping_add(1),
        );
    }
    let mut started = false;
    for n in (0..96).rev() {
        let nibble = ((e[n / 16] >> (4 * (n % 16))) & 15) as usize;
        if !started {
            if nibble != 0 {
                a1(d, tab.wrapping_add(nibble), zero1());
                started = true;
            }
            continue;
        }
        m1(d, d, d);
        m1(d, d, d);
        m1(d, d, d);
        m1(d, d, d);
        if nibble != 0 {
            m1(d, d, tab.wrapping_add(nibble));
        }
    }
}

// =========================================================================
// G1: Jacobian points (X, Y, Z) as three slots, infinity as Z = 0
// =========================================================================

/// `*p = 2·*p`. `t` is four free slots. Infinity stays infinity (`Z3 =
/// 2·Y·Z`), and the curve has no point with `y = 0` (its order is odd).
#[inline(never)]
fn jdbl(p: *mut Fp, t: *mut Fp) {
    let (x, y, z) = (p, p.wrapping_add(1), p.wrapping_add(2));
    let (t0, t1, t2, t3) = (t, t.wrapping_add(1), t.wrapping_add(2), t.wrapping_add(3));
    m1(t0, x, x); // A = X²
    m1(t1, y, y); // B = Y²
    m1(z, y, z);
    a1(z, z, z); // Z3 = 2·Y·Z
    m1(t2, t1, t1); // C = B²
    m1(t3, x, t1);
    m1(t3, t3, &K.four); // D = 4·X·B
    m1(t0, t0, K.three.as_ptr()); // E = 3·A
    m1(x, t0, t0); // F = E²
    a1(t1, t3, t3);
    s1(x, x, t1); // X3 = F − 2·D
    s1(t3, t3, x);
    m1(y, t0, t3);
    m1(t2, t2, &K.eight);
    s1(y, y, t2); // Y3 = E·(D − X3) − 8·C
}

/// `*p = *p + q` for an affine `q = (x, y)` (not infinity), every case: `p`
/// at infinity, `p = q` (a doubling), `p = −q` (infinity). `t` is five free
/// slots.
#[inline(never)]
fn jadd(p: *mut Fp, q: *const Fp, t: *mut Fp) {
    let (x, y, z) = (p, p.wrapping_add(1), p.wrapping_add(2));
    let (qx, qy) = (q, q.wrapping_add(1));
    if is_zero(z) {
        a1(x, qx, zero1());
        a1(y, qy, zero1());
        a1(z, one1(), zero1());
        return;
    }
    let (t0, t1, t2, t3) = (t, t.wrapping_add(1), t.wrapping_add(2), t.wrapping_add(3));
    m1(t0, z, z); // Z²
    m1(t1, qx, t0); // U2
    m1(t0, z, t0);
    m1(t0, qy, t0); // S2
    s1(t1, t1, x); // H
    s1(t0, t0, y); // R
    if is_zero(t1) {
        if is_zero(t0) {
            jdbl(p, t);
        } else {
            a1(z, zero1(), zero1());
        }
        return;
    }
    m1(z, z, t1); // Z3 = Z·H
    m1(t2, t1, t1); // H²
    m1(t3, t1, t2); // H³
    m1(t2, x, t2); // V = X·H²
    m1(x, t0, t0);
    s1(x, x, t3);
    a1(t1, t2, t2);
    s1(x, x, t1); // X3 = R² − H³ − 2·V
    s1(t2, t2, x);
    m1(t2, t0, t2);
    m1(t3, y, t3);
    s1(y, t2, t3); // Y3 = R·(V − X3) − Y·H³
}

/// Whether the affine curve point `q` is in the order-`r` subgroup:
/// `[x²]q = −(β·q.x, q.y)`. `acc` is three free slots, `t` five.
fn in_subgroup(q: *const Fp, acc: *mut Fp, t: *mut Fp) -> bool {
    let (qx, qy) = (q, q.wrapping_add(1));
    let (x, y, z) = (acc, acc.wrapping_add(1), acc.wrapping_add(2));
    a1(x, qx, zero1());
    a1(y, qy, zero1());
    a1(z, one1(), zero1());
    for i in (0..127).rev() {
        jdbl(acc, t);
        if (X_SQUARED >> i) & 1 == 1 {
            jadd(acc, q, t);
        }
    }
    if is_zero(z) {
        return false;
    }
    let (t0, t1) = (t, t.wrapping_add(1));
    m1(t0, z, z);
    m1(t1, &K.beta, qx);
    m1(t1, t1, t0);
    if get(t1) != get(x) {
        return false;
    }
    m1(t0, t0, z);
    s1(t1, zero1(), qy);
    m1(t1, t1, t0);
    get(t1) == get(y)
}

/// A decoded G1 point.
#[derive(PartialEq)]
enum Decoded {
    Infinity,
    /// Its affine coordinates were written to the destination.
    Affine,
    /// Not a compressed G1 point in the subgroup.
    Refused,
}

/// Decodes a compressed G1 point into `q` (two slots): flags, canonical `x`,
/// the curve, the sort flag, the subgroup. `acc` is three free slots, `t`
/// five, `tab` sixteen.
fn decompress(bytes: &[u8; 48], q: *mut Fp, acc: *mut Fp, t: *mut Fp, tab: *mut Fp) -> Decoded {
    let flags = bytes[0];
    if flags & 0x80 == 0 {
        return Decoded::Refused;
    }
    if flags & 0x40 != 0 {
        // Infinity: no sort flag, every other bit zero.
        return if flags == 0xc0 && bytes[1..].iter().all(|&b| b == 0) {
            Decoded::Infinity
        } else {
            Decoded::Refused
        };
    }
    let sort = flags & 0x20 != 0;
    let mut x: Fp = be_limbs(bytes);
    x[5] &= (1 << 61) - 1;
    if !less(&x, &P) {
        return Decoded::Refused;
    }
    let (qx, qy) = (q, q.wrapping_add(1));
    let (t0, t1) = (t, t.wrapping_add(1));
    unsafe { *qx = x };
    m1(t0, qx, qx);
    m1(t0, t0, qx);
    a1(t0, t0, &K.four); // x³ + 4
    pow(qy, t0, &SQRT_EXP, tab);
    m1(t1, qy, qy);
    if get(t1) != get(t0) {
        return Decoded::Refused;
    }
    if less(&HALF_P, &get(qy)) != sort {
        s1(qy, zero1(), qy);
    }
    if in_subgroup(q, acc, t) {
        Decoded::Affine
    } else {
        Decoded::Refused
    }
}

/// `N` little-endian 64-bit limbs of a `8·N`-byte big-endian integer.
fn be_limbs<const N: usize>(bytes: &[u8]) -> [u64; N] {
    core::array::from_fn(|i| {
        let end = bytes.len() - 8 * i;
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&bytes[end - 8..end]);
        u64::from_be_bytes(limb)
    })
}

// =========================================================================
// Fp12: six Fp2 coefficients over w
// =========================================================================

#[inline(always)]
fn xi() -> *const Fp2 {
    &K.xi
}

#[inline(always)]
fn zero2() -> *const Fp2 {
    &K.zero
}

/// `d = a·b`; `d` apart from `a` and `b`. `t` is two free slots.
#[inline(never)]
fn mul12(d: *mut Fp2, a: *const Fp2, b: *const Fp2, t: *mut Fp2) {
    let (t0, h) = (t, t.wrapping_add(1));
    for k in 0..6 {
        let dk = d.wrapping_add(k);
        m2(dk, a, b.wrapping_add(k));
        for i in 1..=k {
            m2(t0, a.wrapping_add(i), b.wrapping_add(k - i));
            a2(dk, dk, t0);
        }
        if k < 5 {
            // The terms past w^5, times ξ.
            m2(h, a.wrapping_add(k + 1), b.wrapping_add(5));
            for i in k + 2..6 {
                m2(t0, a.wrapping_add(i), b.wrapping_add(k + 6 - i));
                a2(h, h, t0);
            }
            m2(h, h, xi());
            a2(dk, dk, h);
        }
    }
}

/// `d = a²`; `d` apart from `a`. `t` is two free slots.
#[inline(never)]
fn sqr12(d: *mut Fp2, a: *const Fp2, t: *mut Fp2) {
    let (t0, t1) = (t, t.wrapping_add(1));
    let a = |i: usize| a.wrapping_add(i);
    let d = |i: usize| d.wrapping_add(i);
    // c0 = a0² + ξ·(2·(a1·a5 + a2·a4) + a3²)
    m2(t0, a(1), a(5));
    m2(t1, a(2), a(4));
    a2(t0, t0, t1);
    a2(t0, t0, t0);
    m2(t1, a(3), a(3));
    a2(t0, t0, t1);
    m2(t0, t0, xi());
    m2(d(0), a(0), a(0));
    a2(d(0), d(0), t0);
    // c1 = 2·(a0·a1 + ξ·(a2·a5 + a3·a4))
    m2(t0, a(2), a(5));
    m2(t1, a(3), a(4));
    a2(t0, t0, t1);
    m2(t0, t0, xi());
    m2(t1, a(0), a(1));
    a2(t0, t0, t1);
    a2(d(1), t0, t0);
    // c2 = 2·(a0·a2 + ξ·a3·a5) + a1² + ξ·a4²
    m2(t0, a(3), a(5));
    m2(t0, t0, xi());
    m2(t1, a(0), a(2));
    a2(t0, t0, t1);
    a2(t0, t0, t0);
    m2(t1, a(1), a(1));
    a2(t0, t0, t1);
    m2(t1, a(4), a(4));
    m2(t1, t1, xi());
    a2(d(2), t0, t1);
    // c3 = 2·(a0·a3 + a1·a2 + ξ·a4·a5)
    m2(t0, a(4), a(5));
    m2(t0, t0, xi());
    m2(t1, a(0), a(3));
    a2(t0, t0, t1);
    m2(t1, a(1), a(2));
    a2(t0, t0, t1);
    a2(d(3), t0, t0);
    // c4 = 2·(a0·a4 + a1·a3) + a2² + ξ·a5²
    m2(t0, a(0), a(4));
    m2(t1, a(1), a(3));
    a2(t0, t0, t1);
    a2(t0, t0, t0);
    m2(t1, a(2), a(2));
    a2(t0, t0, t1);
    m2(t1, a(5), a(5));
    m2(t1, t1, xi());
    a2(d(4), t0, t1);
    // c5 = 2·(a0·a5 + a1·a4 + a2·a3)
    m2(t0, a(0), a(5));
    m2(t1, a(1), a(4));
    a2(t0, t0, t1);
    m2(t1, a(2), a(3));
    a2(t0, t0, t1);
    a2(d(5), t0, t0);
}

/// `d = f·(a + b·w² + c·w³)` with `xc = ξ·c`; `d` apart from `f`. `t` is
/// two free slots.
#[inline(never)]
fn mul_line(
    d: *mut Fp2,
    f: *const Fp2,
    a: *const Fp2,
    b: *const Fp2,
    c: *const Fp2,
    xc: *const Fp2,
    t: *mut Fp2,
) {
    let (xb, t1) = (t as *const Fp2, t.wrapping_add(1));
    let f = |i: usize| f.wrapping_add(i);
    m2(t, b, xi());
    // (first, second, third) of each coefficient: f_k·a + f_i·(b or ξb) + f_j·(c or ξc).
    let rows: [(usize, *const Fp2, usize, *const Fp2); 6] = [
        (4, xb, 3, xc),
        (5, xb, 4, xc),
        (0, b, 5, xc),
        (1, b, 0, c),
        (2, b, 1, c),
        (3, b, 2, c),
    ];
    for (k, &(i, bi, j, cj)) in rows.iter().enumerate() {
        let dk = d.wrapping_add(k);
        m2(dk, f(k), a);
        m2(t1, f(i), bi);
        a2(dk, dk, t1);
        m2(t1, f(j), cj);
        a2(dk, dk, t1);
    }
}

/// `d = f²` for `f` in the cyclotomic subgroup (Granger–Scott); `d` apart
/// from `f`. `t` is two free slots.
#[inline(never)]
fn cyc_sqr(d: *mut Fp2, f: *const Fp2, t: *mut Fp2) {
    cyc_sqr_in::<false>(d, f, t);
}

#[inline(never)]
fn cyc_sqr_in<const COMPRESSED: bool>(d: *mut Fp2, f: *const Fp2, t: *mut Fp2) {
    let (t0, t1) = (t, t.wrapping_add(1));
    let f = |i: usize| f.wrapping_add(i);
    let d = |i: usize| d.wrapping_add(i);
    // For a pair (a, b) = (f_i, f_{i+3}): T = a² + ξ·b², U = a·b; the outputs
    // are 3·T − 2·g and 6·U + 2·g' (6·ξ·U for the pair that wraps).
    let pairs: [(usize, usize, usize, usize, *const Fp2); 3] = [
        (0, 3, 0, 3, &K.six),
        (1, 4, 2, 5, &K.six),
        (2, 5, 4, 1, &K.six_xi),
    ];
    for &(a, b, minus, plus, six) in &pairs[usize::from(COMPRESSED)..] {
        m2(t0, f(a), f(a));
        m2(t1, f(b), f(b));
        m2(t1, t1, xi());
        a2(t0, t0, t1);
        m2(t0, t0, &K.three);
        a2(t1, f(minus), f(minus));
        s2(d(minus), t0, t1);
        m2(t0, f(a), f(b));
        m2(t0, t0, six);
        a2(t1, f(plus), f(plus));
        a2(d(plus), t0, t1);
    }
}

/// `f = conj(f)` (`f^(p^6)`): the odd coefficients negated.
fn conj12(f: *mut Fp2) {
    for i in [1, 3, 5] {
        s2(f.wrapping_add(i), zero2(), f.wrapping_add(i));
    }
}

/// `d = f` (`d` apart from `f`).
fn copy12(d: *mut Fp2, f: *const Fp2) {
    for i in 0..6 {
        a2(d.wrapping_add(i), f.wrapping_add(i), zero2());
    }
}

/// `d = f^p`; `d` apart from `f`.
fn frob12(d: *mut Fp2, f: *const Fp2) {
    a2(d, f, zero2());
    for i in 1..6 {
        // conj(f_i)·γ_i = conj(f_i·conj(γ_i)).
        m2(d.wrapping_add(i), f.wrapping_add(i), &K.frob1[i - 1]);
    }
    for i in 0..6 {
        let imaginary = (d.wrapping_add(i) as *mut Fp).wrapping_add(1);
        s1(imaginary, zero1(), imaginary);
    }
}

/// `d = f^(p²)`; `d` apart from `f`.
fn frob12_2(d: *mut Fp2, f: *const Fp2) {
    a2(d, f, zero2());
    for i in 1..6 {
        m2(d.wrapping_add(i), f.wrapping_add(i), &K.frob2[i - 1]);
    }
}

/// `d = a·b` in `Fp6 = Fp2[v]/(v³ − ξ)` (three slots each); `d` apart from
/// `a` and `b`. `t` is two free slots.
fn mul6(d: *mut Fp2, a: *const Fp2, b: *const Fp2, t: *mut Fp2) {
    let (t0, t1) = (t, t.wrapping_add(1));
    let a = |i: usize| a.wrapping_add(i);
    let b = |i: usize| b.wrapping_add(i);
    let d = |i: usize| d.wrapping_add(i);
    m2(t0, a(1), b(2));
    m2(t1, a(2), b(1));
    a2(t0, t0, t1);
    m2(t0, t0, xi());
    m2(t1, a(0), b(0));
    a2(d(0), t0, t1);
    m2(t0, a(2), b(2));
    m2(t0, t0, xi());
    m2(t1, a(0), b(1));
    a2(t0, t0, t1);
    m2(t1, a(1), b(0));
    a2(d(1), t0, t1);
    m2(t0, a(0), b(2));
    m2(t1, a(1), b(1));
    a2(t0, t0, t1);
    m2(t1, a(2), b(0));
    a2(d(2), t0, t1);
}

/// `d = f⁻¹` (zero for zero); `d` apart from `f`. `s` is 26 free `Fp2` slots.
fn inv12(d: *mut Fp2, f: *const Fp2, s: *mut Fp2) {
    let s = |i: usize| s.wrapping_add(i);
    // f = A + B·w with A = (f0, f2, f4), B = (f1, f3, f5) over v = w².
    let (a, b, a_sq, b_sq, den, u, den_inv, scratch) =
        (s(0), s(3), s(6), s(9), s(12), s(15), s(18), s(21));
    for i in 0..3 {
        a2(a.wrapping_add(i), f.wrapping_add(2 * i), zero2());
        a2(b.wrapping_add(i), f.wrapping_add(2 * i + 1), zero2());
    }
    // f⁻¹ = (A − B·w)/(A² − v·B²).
    mul6(a_sq, a, a, scratch);
    mul6(b_sq, b, b, scratch);
    let at = |base: *mut Fp2, i: usize| base.wrapping_add(i);
    m2(scratch, at(b_sq, 2), xi());
    s2(at(den, 0), at(a_sq, 0), scratch);
    s2(at(den, 1), at(a_sq, 1), at(b_sq, 0));
    s2(at(den, 2), at(a_sq, 2), at(b_sq, 1));
    // The inverse of D = den in Fp6: (U0, U1, U2)/(D0·U0 + ξ·(D2·U1 + D1·U2)).
    let (t0, t1) = (scratch, scratch.wrapping_add(1));
    m2(t0, at(den, 1), at(den, 2));
    m2(t0, t0, xi());
    m2(t1, at(den, 0), at(den, 0));
    s2(at(u, 0), t1, t0); // U0 = D0² − ξ·D1·D2
    m2(t0, at(den, 2), at(den, 2));
    m2(t0, t0, xi());
    m2(t1, at(den, 0), at(den, 1));
    s2(at(u, 1), t0, t1); // U1 = ξ·D2² − D0·D1
    m2(t0, at(den, 1), at(den, 1));
    m2(t1, at(den, 0), at(den, 2));
    s2(at(u, 2), t0, t1); // U2 = D1² − D0·D2
    m2(t0, at(den, 2), at(u, 1));
    m2(t1, at(den, 1), at(u, 2));
    a2(t0, t0, t1);
    m2(t0, t0, xi());
    m2(t1, at(den, 0), at(u, 0));
    a2(t0, t0, t1);
    // The norm vanishes exactly for f = 0. Leave the zero multiplier
    // there in that case, otherwise reuse its inverse for all three cofactors.
    if unsafe { *t0 } != [[0; 6]; 2] {
        unsafe { fp2_raw(t0, t0, t0, INV) };
    }
    for i in 0..3 {
        m2(at(den_inv, i), at(u, i), t0);
    }
    // A·D⁻¹ and −B·D⁻¹, interleaved.
    mul6(a_sq, a, den_inv, scratch);
    mul6(b_sq, b, den_inv, scratch);
    for i in 0..3 {
        a2(d.wrapping_add(2 * i), at(a_sq, i), zero2());
        s2(d.wrapping_add(2 * i + 1), zero2(), at(b_sq, i));
    }
}

/// Restore the coefficients of w^0 and w^3 from a Karabina square.
fn decompress_cyclotomic(f: *mut Fp2, t: *mut Fp2) {
    let [f0, f1, f2, f3, f4, f5] = core::array::from_fn(|i| f.wrapping_add(i));
    let (num, den) = (t, t.wrapping_add(1));
    if unsafe { *f1 == K.zero } {
        if unsafe { *f4 == K.zero } {
            // The only cyclotomic element with both these entries zero is 1.
            unsafe {
                f.cast::<Fp12>()
                    .write([K.one, K.zero, K.zero, K.zero, K.zero, K.zero])
            };
            return;
        }
        m2(num, f2, f5);
        a2(num, num, num);
        unsafe { fp2_raw(den, f4, f4, INV) };
    } else {
        // f3 = (ξ·f5² + 3·f2² − 2·f4)/(4·f1).
        m2(num, f2, f2);
        m2(num, num, &K.three);
        a2(den, f4, f4);
        s2(num, num, den);
        m2(den, f5, f5);
        m2(den, den, xi());
        a2(num, num, den);
        a2(den, f1, f1);
        a2(den, den, den);
        unsafe { fp2_raw(den, den, den, INV) };
    }
    m2(f3, num, den);
    // f0 = 1 + ξ·(2·f3² − 3·f4·f2 + f1·f5).
    m2(num, f3, f3);
    m2(den, f4, f2);
    s2(num, num, den);
    a2(num, num, num);
    s2(num, num, den);
    m2(den, f1, f5);
    a2(num, num, den);
    m2(num, num, xi());
    a2(f0, num, &K.one);
}

/// `d = m^x` for the curve's (negative) parameter, `m` in the cyclotomic
/// subgroup; `d` apart from `m`. `bufs` is two free `Fp12`, `t` two free
/// `Fp2` slots.
fn exp_x(d: *mut Fp2, m: *const Fp2, bufs: [*mut Fp2; 2], t: *mut Fp2) {
    // |x| has bits 63, 62, 60, 57, 48, and 16 set. In a long run of
    // squarings, keep only four coefficients until the next multiply.
    let mut src = m;
    let mut next = 0;
    for (run, squares) in [1, 2, 3, 9, 32, 16].into_iter().enumerate() {
        for _ in 0..squares {
            if squares >= 9 {
                cyc_sqr_in::<true>(bufs[next], src, t);
            } else {
                cyc_sqr(bufs[next], src, t);
            }
            src = bufs[next];
            next ^= 1;
        }
        if squares >= 9 {
            decompress_cyclotomic(bufs[next ^ 1], t);
        }
        if run != 5 {
            mul12(bufs[next], src, m, t);
            src = bufs[next];
            next ^= 1;
        }
    }
    // The parameter is negative: conjugate (the inverse there).
    for i in 0..6 {
        if i % 2 == 0 {
            a2(d.wrapping_add(i), src.wrapping_add(i), zero2());
        } else {
            s2(d.wrapping_add(i), zero2(), src.wrapping_add(i));
        }
    }
}

// =========================================================================
// The verify
// =========================================================================

/// The Miller loop's product for the pairs (`p1`, −G2) and (`pi`, [τ]G2):
/// `p1` Jacobian and not infinity, `pi` affine. Returns the buffer (one of
/// `bufs`) that holds it. `e` is ten free `Fp2` slots (zeroed), `t` two more,
/// `ft` three free `Fp` slots. When seeded, `bufs[0]` already holds a
/// copy of the root.
fn miller(
    p1: *const Fp,
    pi: *const Fp,
    bufs: [*mut Fp2; 2],
    e: *mut Fp2,
    t: *mut Fp2,
    ft: *mut Fp,
    root: Option<*const Fp2>,
) -> *mut Fp2 {
    let (x, y, z) = (p1, p1.wrapping_add(1), p1.wrapping_add(2));
    let e = |i: usize| e.wrapping_add(i);
    // Base-field values as Fp2 with a zero second half (the slots are zeroed).
    let (z_cubed, xz, y1, y2, x2, xi_y1, xi_y2, la, lb) =
        (e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7), e(8));
    m1(ft, z, z);
    m1(z_cubed as *mut Fp, ft, z);
    m1(xz as *mut Fp, x, z);
    a1(y1 as *mut Fp, y, zero1());
    a1(x2 as *mut Fp, pi, zero1());
    a1(y2 as *mut Fp, pi.wrapping_add(1), zero1());
    m2(xi_y1, y1, xi());
    m2(xi_y2, y2, xi());

    let mut cur = bufs[0];
    let mut next = bufs[1];
    let mut started = root.is_some();
    let mut k = 0;
    let both = |cur: &mut *mut Fp2, next: &mut *mut Fp2, started: &mut bool, k: usize| {
        let line = &K.lines[k];
        // P1's line, times Z³: A·Z³ + B·X·Z·w² + Y·w³.
        m2(la, &line[0][0], z_cubed);
        m2(lb, &line[0][1], xz);
        if *started {
            mul_line(*next, *cur, la, lb, y1, xi_y1, t);
            core::mem::swap(cur, next);
        } else {
            // The product so far is 1: it becomes the line itself.
            let c = |i: usize| cur.wrapping_add(i);
            a2(c(0), la, zero2());
            a2(c(1), zero2(), zero2());
            a2(c(2), lb, zero2());
            a2(c(3), y1, zero2());
            a2(c(4), zero2(), zero2());
            a2(c(5), zero2(), zero2());
            *started = true;
        }
        // π's line: A + B·x·w² + y·w³.
        m2(lb, &line[1][1], x2);
        mul_line(*next, *cur, &line[1][0], lb, y2, xi_y2, t);
        core::mem::swap(cur, next);
    };
    for i in (0..63).rev() {
        if started {
            sqr12(next, cur, t);
            core::mem::swap(&mut cur, &mut next);
        }
        both(&mut cur, &mut next, &mut started, k);
        k += 1;
        if (X_ABS >> i) & 1 == 1 {
            both(&mut cur, &mut next, &mut started, k);
            k += 1;
            if let Some(root) = root {
                mul12(next, cur, root, t);
                core::mem::swap(&mut cur, &mut next);
            }
        }
    }
    cur
}

/// `f^(3·(p^12 − 1)/r)`, in one of `w`: the pairing product's cube, 1 iff the
/// product is. `w` are seven free `Fp12` (apart from `f`), `s` 28 free `Fp2`
/// slots. `f` is left conjugated.
fn final_exponentiation(f: *mut Fp2, w: [*mut Fp2; 7], s: *mut Fp2) -> *const Fp2 {
    let [m, a, b, c, e, b0, b1] = w;
    let bufs = [b0, b1];
    let t2 = s.wrapping_add(26);
    // Zero stays zero and has no inverse.
    if unsafe { *f.cast::<Fp12>() == [K.zero; 6] } {
        return f;
    }
    // m = f^((p^6 − 1)(p² + 1)).
    inv12(a, f, s);
    conj12(f);
    mul12(b, f, a, t2);
    frob12_2(a, b);
    mul12(m, a, b, t2);
    // a = m^(x − 1), then a = m^((x − 1)²).
    exp_x(e, m, bufs, t2);
    copy12(c, m);
    conj12(c);
    mul12(a, e, c, t2);
    exp_x(e, a, bufs, t2);
    conj12(a);
    mul12(b, e, a, t2);
    // a = b^(x + p).
    exp_x(e, b, bufs, t2);
    frob12(c, b);
    mul12(a, e, c, t2);
    // b = a^(x² + p² − 1).
    exp_x(e, a, bufs, t2);
    exp_x(c, e, bufs, t2);
    frob12_2(e, a);
    mul12(b, c, e, t2);
    conj12(a);
    mul12(c, b, a, t2);
    // c·m³.
    cyc_sqr(a, m, t2);
    mul12(b, a, m, t2);
    mul12(a, c, b, t2);
    a
}

/// Whether the `Fp12` at `f` (a result of calls) is 1.
fn is_one12(f: *const Fp2) -> bool {
    let f = unsafe { *(f as *const Fp12) };
    f[0] == K.one && f[1..].iter().all(|c| *c == K.zero)
}

/// The check, or `None` when the work area or the constants do not fit the
/// calls' address rule (the caller then checks in software).
pub(crate) fn verify_kzg_proof(
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
    root: Option<&Fp12>,
) -> Option<Result<(), CryptoError>> {
    let mut work = Work::new();
    if !work.fits() {
        return None;
    }
    Some(verify_in(&mut work, commitment, z, y, proof, root))
}

fn verify_in(
    work: &mut Work,
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
    root: Option<&Fp12>,
) -> Result<(), CryptoError> {
    let verified = match prepare_kzg(work, commitment, z, y, proof)? {
        Some(verified) => verified,
        None => {
            if let Some(root) = root {
                work.fp12[9] = *root;
                let f = kzg_miller(work, true);
                if accepts_root(work, f) {
                    return Ok(());
                }
                // Restore the zero imaginary parts of the base values in the
                // line scratch. The input points stayed read-only.
                work.fp2[..10].fill(K.zero);
            }
            let f = kzg_miller(work, false);
            finish_miller(work, f, 12)
        }
    };
    if verified {
        Ok(())
    } else {
        Err(CryptoError::VerificationFailed)
    }
}

/// Validate the inputs and prepare the two G1 evaluation points.
/// `Some` gives the result when at least one point is infinity.
fn prepare_kzg(
    work: &mut Work,
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
) -> Result<Option<bool>, CryptoError> {
    let fp = work.fp.as_mut_ptr();
    let slot = |i: usize| fp.wrapping_add(i);
    // Base-field slots: the two points, the accumulator, scratch, the table.
    let (c, pi, acc, t, tab) = (slot(0), slot(2), slot(4), slot(7), slot(13));
    let not_a_point = || CryptoError::InvalidPoint("not a compressed G1 point in the subgroup");

    let commitment = decompress(commitment, c, slot(30), t, tab);
    if commitment == Decoded::Refused {
        return Err(not_a_point());
    }
    let z: [u64; 4] = be_limbs(z);
    if !less(&z, &R) {
        return Err(CryptoError::InvalidInput("z is not below r"));
    }
    let y: [u64; 4] = be_limbs(y);
    if !less(&y, &R) {
        return Err(CryptoError::InvalidInput("y is not below r"));
    }
    let proof = decompress(proof, pi, slot(30), t, tab);
    if proof == Decoded::Refused {
        return Err(not_a_point());
    }

    // P1 = [z]π − [y]G1 + C, one double-and-add over both scalars.
    let z = if proof == Decoded::Affine { z } else { [0; 4] };
    a1(acc.wrapping_add(2), zero1(), zero1());
    let bit = |v: &[u64; 4], i: usize| (v[i / 64] >> (i % 64)) & 1 == 1;
    let top = (0..256).rev().find(|&i| bit(&z, i) || bit(&y, i));
    if let Some(top) = top {
        for i in (0..=top).rev() {
            jdbl(acc, t);
            if bit(&z, i) {
                jadd(acc, pi, t);
            }
            if bit(&y, i) {
                jadd(acc, K.neg_g1.as_ptr(), t);
            }
        }
    }
    if commitment == Decoded::Affine {
        jadd(acc, c, t);
    }
    let p1_is_infinity = is_zero(acc.wrapping_add(2));
    Ok(if proof == Decoded::Infinity {
        Some(p1_is_infinity)
    } else if p1_is_infinity {
        Some(false)
    } else {
        None
    })
}

fn kzg_miller(work: &mut Work, seeded: bool) -> usize {
    if seeded {
        work.fp12[0] = work.fp12[9];
    }
    let fp = work.fp.as_mut_ptr();
    let fp2 = work.fp2.as_mut_ptr();
    let fp12 = work.fp12.as_mut_ptr();
    let buf = |i: usize| fp12.wrapping_add(i).cast::<Fp2>();
    let f = miller(
        fp.wrapping_add(4),
        fp.wrapping_add(2),
        [buf(0), buf(1)],
        fp2,
        fp2.wrapping_add(10),
        fp.wrapping_add(7),
        seeded.then(|| buf(9).cast_const()),
    );
    usize::from(f == buf(1))
}

#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub(crate) fn raw_kzg_pairing(
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
    root: Option<&Fp12>,
) -> Result<Option<Fp12>, CryptoError> {
    let mut work = Work::new();
    if prepare_kzg(&mut work, commitment, z, y, proof)?.is_some() {
        return Ok(None);
    }
    if let Some(root) = root {
        work.fp12[9] = *root;
    }
    let f = kzg_miller(&mut work, root.is_some());
    Ok(Some(work.fp12[f]))
}

/// Canonical G1 endomorphism coefficient, shared with the EIP-2537 check.
pub(crate) fn beta() -> Fp {
    K.beta
}

#[cfg(test)]
#[path = "tests/kzg_fast_tests.rs"]
mod tests;
