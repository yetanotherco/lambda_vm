//! 256-bit modular arithmetic over the three 256-bit VM calls: the opcode
//! hooks of ADDMOD, MULMOD, DIV, SDIV, MOD and SMOD (`Crypto::addmod256_le`,
//! `mulmod256_le`, `div256_le`, `rem256_le`, and the big-endian
//! `Crypto::mulmod256`) and MODEXP.
//!
//! - ARITH256 (`ECALL −13`): `D = N mod M`, `N = X·Y` or `X + Y`.
//! - ARITH256_WIDE (`ECALL −14`): `X·Y + C + E` split at `2^256`.
//! - ARITH256_DIV (`ECALL −15`): the quotient and remainder of a 512-bit value
//!   by a 256-bit one.
//!
//! Each call's result is proven by its table whatever the operands, so nothing
//! here is trusted beyond the calls' definitions. What the module guarantees
//! is completeness: it never makes a call the executor refuses (which would
//! stop the VM). A multiply-mod is made only with an operand below the
//! modulus, a divide only with its high half below the divisor, the modulus is
//! never zero, and operands whose addresses a call cannot take (32 bytes that
//! cross a `2^32` boundary of the low address word) send the whole computation
//! to ethrex's own software instead: the trait's default methods, reached
//! through [`Software`], which overrides none.
//!
//! MODEXP with a one-digit modulus (at most 32 significant bytes) is
//! square-and-multiply over ARITH256. With 2 to any number of 256-bit digits
//! it works modulo `V = M·2^s` (`s` the shift that sets the top bit of `M`'s
//! top digit): schoolbook products on the wide call, each reduced by Knuth's
//! division over 256-bit digits, each quotient digit's estimate from one
//! divide call; a final reduction takes the result mod `M` (values congruent
//! mod `V` are congruent mod `M`). Even and odd moduli alike.

// Limb arithmetic reads several arrays at one position: loops over the
// position say so most plainly.
#![allow(clippy::needless_range_loop)]

use ethrex_crypto::{Crypto, CryptoError};

/// The `Crypto` trait's defaults: ethrex's software paths.
#[derive(Debug)]
pub(crate) struct Software;

impl Crypto for Software {}

/// A 256-bit value: four little-endian 64-bit limbs (the call's layout).
pub(crate) type U256 = [u64; 4];

pub(crate) const ZERO: U256 = [0; 4];
pub(crate) const ONE: U256 = [1, 0, 0, 0];
pub(crate) const OP_MUL: u64 = 0;
pub(crate) const OP_ADD: u64 = 1;
pub(crate) const OP_SUB: u64 = 2;

/// The call, as this module makes it. `false` when the operands' addresses
/// cannot take it (nothing written): the caller then computes in software.
pub(crate) trait Call {
    /// `x = op(x, y) mod m` (`op` 0 multiply, 1 add).
    fn op(&mut self, x: &mut U256, y: &U256, m: &U256, op: u64) -> bool;
    /// `x = x² mod m`.
    fn square(&mut self, x: &mut U256, m: &U256) -> bool;
    /// `(c, e)` = the low and high halves of `x·y + c + e`.
    fn muladd(&mut self, c: &mut U256, e: &mut U256, x: &U256, y: &U256) -> bool;
    /// `(hi, lo)` = the quotient and remainder of `(hi·2^256 + lo) / m`
    /// (`m ≠ 0`, `hi < m`).
    fn div(&mut self, hi: &mut U256, lo: &mut U256, m: &U256) -> bool;
    /// Whether every operand in these buffers fits the calls' address rule,
    /// checked once so the loops over them can skip it ([`Self::muladd_fitting`]).
    fn buffers_fit(&self, _buffers: &[&[U256]]) -> bool {
        true
    }
    /// [`Self::muladd`] on operands that fit: each in a buffer
    /// [`Self::buffers_fit`] took, or on the stack (the stack lies within 256 MiB
    /// below `2^64 − 16`, whose only `2^32` boundary is at its top, so a
    /// 32-byte value on it never crosses one).
    fn muladd_fitting(&mut self, c: &mut U256, e: &mut U256, x: &U256, y: &U256) -> bool {
        self.muladd(c, e, x, y)
    }
    /// [`Self::div`] on operands that fit (as [`Self::muladd_fitting`]).
    fn div_fitting(&mut self, hi: &mut U256, lo: &mut U256, m: &U256) -> bool {
        self.div(hi, lo, m)
    }
}

/// The VM call (riscv64 guests).
#[cfg(target_arch = "riscv64")]
pub(crate) struct Vm;

#[cfg(target_arch = "riscv64")]
impl Call for Vm {
    #[inline(always)]
    fn op(&mut self, x: &mut U256, y: &U256, m: &U256, op: u64) -> bool {
        use lambda_vm_syscalls::arith;
        if !arith::fits(x, y, m) {
            return false;
        }
        // SAFETY: live operands; `m ≠ 0` and (for a multiply) `x < m` by the
        // callers below; the addresses fit.
        unsafe { arith::arith256_raw(x, y, m, op) };
        true
    }

    #[inline(always)]
    fn square(&mut self, x: &mut U256, m: &U256) -> bool {
        use lambda_vm_syscalls::arith;
        if !arith::fits(x, x, m) {
            return false;
        }
        let p: *mut U256 = x;
        // SAFETY: as above, `x < m`.
        unsafe { arith::arith256_raw(p, p, m, OP_MUL) };
        true
    }

    #[inline(always)]
    fn muladd(&mut self, c: &mut U256, e: &mut U256, x: &U256, y: &U256) -> bool {
        use lambda_vm_syscalls::arith;
        if !arith::fits(c, e, x) || !arith::addresses_ok([y.as_ptr() as u64; 3]) {
            return false;
        }
        // SAFETY: live operands; `c`, `e` apart by their borrows.
        unsafe { arith::muladd_raw(c, e, x, y) };
        true
    }

    #[inline(always)]
    fn div(&mut self, hi: &mut U256, lo: &mut U256, m: &U256) -> bool {
        use lambda_vm_syscalls::arith;
        if !arith::fits(hi, lo, m) {
            return false;
        }
        // SAFETY: live operands, `hi`, `lo` apart; `m ≠ 0` and `hi < m` by the
        // callers below.
        unsafe { arith::div_raw(hi, lo, m) };
        true
    }

    fn buffers_fit(&self, buffers: &[&[U256]]) -> bool {
        const TOP: u64 = 1 << 32;
        buffers.iter().all(|b| {
            let start = b.as_ptr() as u64;
            b.is_empty() || (start & (TOP - 1)) + 32 * b.len() as u64 <= TOP
        })
    }

    #[inline(always)]
    fn muladd_fitting(&mut self, c: &mut U256, e: &mut U256, x: &U256, y: &U256) -> bool {
        // SAFETY: live operands, `c`, `e` apart; their addresses fit (the
        // trait's contract).
        unsafe { lambda_vm_syscalls::arith::muladd_raw(c, e, x, y) };
        true
    }

    #[inline(always)]
    fn div_fitting(&mut self, hi: &mut U256, lo: &mut U256, m: &U256) -> bool {
        // SAFETY: as `div`, the addresses fitting by the trait's contract.
        unsafe { lambda_vm_syscalls::arith::div_raw(hi, lo, m) };
        true
    }
}

/// `b` (32 bytes, big-endian) as limbs.
#[inline(always)]
pub(crate) fn limbs_be(b: &[u8; 32]) -> U256 {
    core::array::from_fn(|i| {
        let mut w = [0u8; 8];
        w.copy_from_slice(&b[24 - 8 * i..32 - 8 * i]);
        u64::from_be_bytes(w)
    })
}

/// `v` as 32 big-endian bytes.
#[inline(always)]
pub(crate) fn be_bytes(v: &U256) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[24 - 8 * i..32 - 8 * i].copy_from_slice(&v[i].to_be_bytes());
    }
    out
}

#[inline(always)]
pub(crate) fn lt(a: &U256, b: &U256) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// `a·b mod m` for 32-byte big-endian operands (`0` when `m = 0`): one
/// multiply call when `a < m` or `b < m`, else an add-zero reduction of `a`
/// first.
pub(crate) fn mulmod256(
    a: &[u8; 32],
    b: &[u8; 32],
    m: &[u8; 32],
    call: &mut impl Call,
) -> [u8; 32] {
    let m_l = limbs_be(m);
    if m_l == ZERO {
        return [0; 32];
    }
    let mut x = limbs_be(a);
    let y = limbs_be(b);
    if !lt(&x, &m_l) && !lt(&y, &m_l) && !call.op(&mut x, &ZERO, &m_l, OP_ADD) {
        return Software.mulmod256(a, b, m);
    }
    if !call.op(&mut x, &y, &m_l, OP_MUL) {
        return Software.mulmod256(a, b, m);
    }
    be_bytes(&x)
}

// The opcode hooks on little-endian limbs. Each answers the opcode's EVM
// result, or `None` (a call the addresses cannot take) to leave the opcode to
// the interpreter's own code. The divisions a few instructions answer (a
// divisor of at most 32 bits, a power of two, one limb by one limb) make no
// call and no row. A zero modulus or divisor never reaches a call.

/// ADDMOD: `(a + b) mod m`, one ARITH256 add (both operands may be
/// unreduced; the 257-bit sum is the call's own).
#[inline(always)]
pub(crate) fn addmod_le(a: &U256, b: &U256, m: &U256, call: &mut impl Call) -> Option<U256> {
    if *m == ZERO {
        return Some(ZERO);
    }
    let mut x = *a;
    call.op(&mut x, b, m, OP_ADD).then_some(x)
}

/// MULMOD: `(a · b) mod m`, one ARITH256 multiply with the operand below `m`
/// in `X`, after an add-zero reduction of `a` when neither is.
#[inline(always)]
pub(crate) fn mulmod_le(a: &U256, b: &U256, m: &U256, call: &mut impl Call) -> Option<U256> {
    if *m == ZERO {
        return Some(ZERO);
    }
    let (mut x, y) = if lt(a, m) {
        (*a, b)
    } else if lt(b, m) {
        (*b, a)
    } else {
        let mut x = *a;
        if !call.op(&mut x, &ZERO, m, OP_ADD) {
            return None;
        }
        (x, b)
    };
    call.op(&mut x, y, m, OP_MUL).then_some(x)
}

/// Whether a division is cheaper in a few instructions than a call (and its
/// row): a divisor of at most 32 bits (zero included) or a power of two that
/// fits a limb, or a one-limb dividend over a one-limb divisor.
#[inline(always)]
fn division_is_cheap(a: &U256, b: &U256) -> bool {
    (b[1] | b[2] | b[3]) == 0
        && (b[0] <= u64::from(u32::MAX) || (a[1] | a[2] | a[3]) == 0 || b[0].is_power_of_two())
}

/// DIV (and SDIV's magnitudes): `a / b`, one ARITH256_DIV call with a zero
/// high half (below any nonzero divisor), or [`div_cheap`].
#[inline(always)]
pub(crate) fn div_le(a: &U256, b: &U256, call: &mut impl Call) -> Option<U256> {
    if division_is_cheap(a, b) {
        return Some(div_cheap(a, b));
    }
    if lt(a, b) {
        return Some(ZERO);
    }
    let mut hi = ZERO;
    let mut lo = *a;
    call.div(&mut hi, &mut lo, b).then_some(hi)
}

/// MOD (and SMOD's magnitudes): `a mod b`, one ARITH256 add of zero, or
/// [`rem_cheap`].
#[inline(always)]
pub(crate) fn rem_le(a: &U256, b: &U256, call: &mut impl Call) -> Option<U256> {
    if division_is_cheap(a, b) {
        return Some(rem_cheap(a, b));
    }
    if lt(a, b) {
        return Some(*a);
    }
    let mut x = *a;
    call.op(&mut x, &ZERO, b, OP_ADD).then_some(x)
}

/// `-v` in two's complement.
#[inline(always)]
fn negate(v: &U256) -> U256 {
    let mut out = [0u64; 4];
    let mut carry = true;
    for i in 0..4 {
        let (d, c) = (!v[i]).overflowing_add(u64::from(carry));
        out[i] = d;
        carry = c;
    }
    out
}

/// `|v|` of a two's-complement value, and whether `v` was negative.
#[inline(always)]
fn magnitude(v: &U256) -> (U256, bool) {
    if v[3] >> 63 == 1 {
        (negate(v), true)
    } else {
        (*v, false)
    }
}

/// `a / b` for [`division_is_cheap`]'s cases, in a few instructions.
#[inline(always)]
fn div_cheap(a: &U256, b: &U256) -> U256 {
    let d = b[0];
    if d == 0 {
        ZERO
    } else if (a[1] | a[2] | a[3]) == 0 {
        [a[0] / d, 0, 0, 0]
    } else if d.is_power_of_two() {
        // Shift right by k < 64 bits.
        let k = d.trailing_zeros();
        if k == 0 {
            return *a;
        }
        core::array::from_fn(|i| (a[i] >> k) | if i < 3 { a[i + 1] << (64 - k) } else { 0 })
    } else {
        // d < 2^32: long division by base-2^32 digits; each partial
        // remainder is below d, so it and the next digit fit in 64 bits.
        let mut q = ZERO;
        let mut r = 0u64;
        for i in (0..4).rev() {
            let hi = (r << 32) | (a[i] >> 32);
            r = hi % d;
            let lo = (r << 32) | (a[i] & u64::from(u32::MAX));
            q[i] = ((hi / d) << 32) | (lo / d);
            r = lo % d;
        }
        q
    }
}

/// `a mod b` for [`division_is_cheap`]'s cases, in a few instructions.
#[inline(always)]
fn rem_cheap(a: &U256, b: &U256) -> U256 {
    let d = b[0];
    if d == 0 {
        ZERO
    } else if (a[1] | a[2] | a[3]) == 0 {
        [a[0] % d, 0, 0, 0]
    } else if d.is_power_of_two() {
        [a[0] & (d - 1), 0, 0, 0]
    } else {
        // d < 2^32, as in `div_cheap`.
        let mut r = 0u64;
        for i in (0..4).rev() {
            r = ((r << 32) | (a[i] >> 32)) % d;
            r = ((r << 32) | (a[i] & u64::from(u32::MAX))) % d;
        }
        [r, 0, 0, 0]
    }
}

/// SDIV: `a / b` on two's-complement operands, rounded toward zero (zero for
/// a zero divisor; `−2^255 / −1` wraps to `−2^255`): the magnitudes' DIV.
#[inline(always)]
pub(crate) fn sdiv_le(a: &U256, b: &U256, call: &mut impl Call) -> Option<U256> {
    let (ma, na) = magnitude(a);
    let (mb, nb) = magnitude(b);
    let q = div_le(&ma, &mb, call)?;
    Some(if na != nb { negate(&q) } else { q })
}

/// SMOD: the remainder of SDIV, with the dividend's sign (zero for a zero
/// divisor): the magnitudes' MOD.
#[inline(always)]
pub(crate) fn smod_le(a: &U256, b: &U256, call: &mut impl Call) -> Option<U256> {
    let (ma, na) = magnitude(a);
    let (mb, _) = magnitude(b);
    let r = rem_le(&ma, &mb, call)?;
    Some(if na { negate(&r) } else { r })
}

/// MODEXP: `base^exp mod modulus` as `modulus.len()` big-endian bytes, as
/// ethrex's default computes it (`0` for a zero modulus, `1 mod m` for a zero
/// exponent), through the calls ([`modexp_calls`]); ethrex's software when an
/// operand's address cannot take a call.
pub(crate) fn modexp(
    base: &[u8],
    exp: &[u8],
    modulus: &[u8],
    call: &mut impl Call,
) -> Result<Vec<u8>, CryptoError> {
    match modexp_calls(base, exp, modulus, call) {
        Some(result) => Ok(result),
        None => Software.modexp(base, exp, modulus),
    }
}

/// [`modexp`] through the calls alone (`None`: a call the operands' addresses
/// could not take). A modulus of 0 or 1 gives 0 with no call; a zero exponent
/// gives 1 with no call; a base that reduces to 0 or 1 gives itself after its
/// reduction, before any square. Else square-and-multiply from the exponent's
/// top bit, every operand below the modulus: on ARITH256 when the modulus has
/// at most 32 significant bytes, on the wide and divide calls above that.
fn modexp_calls(base: &[u8], exp: &[u8], modulus: &[u8], call: &mut impl Call) -> Option<Vec<u8>> {
    let m = digits_be(modulus);
    if m.len() == 1 && (m[0] == ZERO || m[0] == ONE) {
        return Some(vec![0; modulus.len()]);
    }
    if exp.iter().all(|&e| e == 0) {
        // 1 mod m, and m > 1: before the base's reduction.
        return Some(bytes_be(&[ONE], modulus.len()));
    }
    let result = if m.len() == 1 {
        let b = reduce_to_one(&digits_be(base), &m[0], call)?;
        vec![modexp_limbs(&b, exp, &m[0], call)?]
    } else {
        modexp_digits(&digits_be(base), exp, &m, call)?
    };
    // The result is below the modulus, so it fits `modulus.len()` bytes.
    Some(bytes_be(&result, modulus.len()))
}

/// `digits` (a value below `2^(8·len)`) as `len` big-endian bytes, a digit at
/// a time.
fn bytes_be(digits: &[U256], len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for (i, digit) in digits.iter().enumerate() {
        let end = len.saturating_sub(32 * i);
        if end == 0 {
            debug_assert_eq!(*digit, ZERO, "a value below 2^(8·len)");
            continue;
        }
        let n = end.min(32);
        out[end - n..end].copy_from_slice(&be_bytes(digit)[32 - n..]);
    }
    out
}

// ── many digits ──────────────────────────────────────────────────────────────

/// A number as 256-bit digits, least significant first.
type Digits = Vec<U256>;

/// `bytes` (big-endian, any length) as digits: at least one, no zero digit
/// above the first nonzero one.
fn digits_be(bytes: &[u8]) -> Digits {
    let first = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
    let significant = &bytes[first..];
    let mut out: Digits = significant
        .rchunks(32)
        .map(|chunk| {
            let mut padded = [0u8; 32];
            padded[32 - chunk.len()..].copy_from_slice(chunk);
            limbs_be(&padded)
        })
        .collect();
    if out.is_empty() {
        out.push(ZERO);
    }
    out
}

/// `digits` reduced below the one-digit `m` by divide calls from the top
/// digit down (`None`: a call the addresses could not take; `m = 0`: zero).
fn reduce_to_one(digits: &[U256], m: &U256, call: &mut impl Call) -> Option<U256> {
    if *m == ZERO {
        return Some(ZERO);
    }
    if digits.len() == 1 && lt(&digits[0], m) {
        return Some(digits[0]);
    }
    let mut r = ZERO;
    for d in digits.iter().rev() {
        let mut lo = *d;
        if !call.div(&mut r, &mut lo, m) {
            return None;
        }
        r = lo;
    }
    Some(r)
}

/// `v << s` (`s < 256`) with one more digit.
fn shl_bits(v: &[U256], s: u32) -> Digits {
    let mut out = vec![ZERO; v.len() + 1];
    for (i, d) in v.iter().enumerate() {
        for (j, &limb) in d.iter().enumerate() {
            let at = 4 * i + j;
            let (word, bit) = ((at * 64 + s as usize) / 64, (s % 64) as u64);
            out[word / 4][word % 4] |= limb << bit;
            if bit != 0 {
                let next = word + 1;
                out[next / 4][next % 4] |= limb >> (64 - bit);
            }
        }
    }
    out
}

/// `v >> s` (`s < 256`) in place.
fn shr_bits(v: &mut [U256], s: u32) {
    let limbs = 4 * v.len();
    let get = |v: &[U256], at: usize| if at < limbs { v[at / 4][at % 4] } else { 0 };
    let (skip, bit) = ((s / 64) as usize, s % 64);
    for at in 0..limbs {
        let lo = get(v, at + skip);
        let hi = get(v, at + skip + 1);
        v[at / 4][at % 4] = if bit == 0 {
            lo
        } else {
            (lo >> bit) | (hi << (64 - bit))
        };
    }
}

/// `a += b` (`b` no longer than `a`), the carry through `a`'s top; the carry
/// out.
fn add_digits(a: &mut [U256], b: &[U256]) -> bool {
    let mut carry = false;
    for (i, x) in a.iter_mut().enumerate() {
        let y = b.get(i).copied().unwrap_or(ZERO);
        for l in 0..4 {
            let (s1, c1) = x[l].overflowing_add(y[l]);
            let (s2, c2) = s1.overflowing_add(u64::from(carry));
            x[l] = s2;
            carry = c1 || c2;
        }
    }
    carry
}

/// `B^n − v` for a nonzero `v` of `n` digits (`B = 2^256`): its two's
/// complement.
fn complement(v: &[U256]) -> Digits {
    let mut out: Digits = v.iter().map(|d| d.map(|l| !l)).collect();
    add_digits(&mut out, &[ONE]);
    out
}

/// `u mod v` in place, left in `u[..n]`; the digits above it are left as
/// scratch. `v` (`n` digits) is normalized (its top digit's top bit set),
/// `w = B^n − v` (`B = 2^256`), `v_low_zero` whether `v`'s digits below the
/// top are all zero, and `u`'s top `n` digits, read as a number, are below
/// `v`. Every operand must fit the calls' address rule (`Call::muladd_fitting`).
///
/// Knuth's algorithm D over 256-bit digits. A quotient digit's estimate `q̂`
/// (at least the true digit, at most two above it) is the divide call of the
/// window's top two digits by `v`'s top digit, made in place: they become
/// `q̂` and the remainder `r̂`. What is left to take away is `q̂·v_low` (`v`
/// without its top digit), taken as `+ q̂·(B^n − v_low) − q̂·B^n` by `n` wide
/// calls in place (the digits of `B^n − v_low` are `w`'s low `n − 1`, which are
/// `B^(n−1) − v_low` when `v_low ≠ 0`, and `B − 1` on top): the chain's carry
/// is `q̂` when the window stays at or above zero, else one or two less, and
/// as many additions of `v` follow (at most two). When the window's top digit
/// equals `v`'s, `q̂ = B − 1` with no call and the whole of `q̂·v` is taken by
/// `w` the same way.
#[inline(always)]
fn reduce_digits(
    u: &mut [U256],
    v: &[U256],
    w: &[U256],
    v_low_zero: bool,
    call: &mut impl Call,
) -> bool {
    let n = v.len();
    let top = &v[n - 1];
    if u.len() <= n {
        return true;
    }
    for j in (0..u.len() - n).rev() {
        let short = if lt(&u[j + n], top) {
            // The window's top two digits become q̂ (left in u[j + n] and
            // read there) and r̂.
            let (low, high) = u.split_at_mut(j + n);
            if !call.div_fitting(&mut high[0], &mut low[j + n - 1], top) {
                return false;
            }
            let qhat = &high[0];
            if v_low_zero {
                // Nothing below the top digit to take away: r̂ is the top digit.
                0
            } else {
                // The window (u_low, r̂) plus q̂·(B^n − v_low), whose digits are
                // w_low's and, on top, B − 1: the window less q̂·v_low, plus
                // q̂·B^n. Its n low digits stay in place; its top digit H
                // (the carry) is q̂, or q̂ less one or two when the window
                // went below zero.
                let ones = [u64::MAX; 4];
                let mut carry = ZERO;
                for i in 0..n - 1 {
                    if !call.muladd_fitting(&mut low[j + i], &mut carry, qhat, &w[i]) {
                        return false;
                    }
                }
                if !call.muladd_fitting(&mut low[j + n - 1], &mut carry, qhat, &ones) {
                    return false;
                }
                if carry == *qhat {
                    0
                } else {
                    match sub256(qhat, &carry) {
                        ([1, 0, 0, 0], false) => 1,
                        ([2, 0, 0, 0], false) => 2,
                        _ => return false,
                    }
                }
            }
        } else {
            let qhat = [u64::MAX; 4];
            let mut carry = ZERO;
            for i in 0..n {
                if !call.muladd_fitting(&mut u[j + i], &mut carry, &qhat, &w[i]) {
                    return false;
                }
            }
            // The top digit u[j + n] + carry − q̂, mod B: 0, −1 or −2.
            let (sum, _) = add256(&u[j + n], &carry);
            let (d, _) = sub256(&sum, &qhat);
            let high_ones = d[1..].iter().all(|&l| l == u64::MAX);
            match d[0] {
                _ if d == ZERO => 0,
                u64::MAX if high_ones => 1,
                0xFFFF_FFFF_FFFF_FFFE if high_ones => 2,
                _ => return false,
            }
        };
        let mut short = short;
        while short > 0 {
            if add_digits(&mut u[j..j + n], v) {
                short -= 1;
            }
        }
    }
    true
}

/// `a + b` and the carry out.
fn add256(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = ZERO;
    let mut carry = false;
    for l in 0..4 {
        let (s1, c1) = a[l].overflowing_add(b[l]);
        let (s2, c2) = s1.overflowing_add(u64::from(carry));
        out[l] = s2;
        carry = c1 || c2;
    }
    (out, carry)
}

/// `a − b` and the borrow out.
fn sub256(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = ZERO;
    let mut borrow = false;
    for l in 0..4 {
        let (s1, b1) = a[l].overflowing_sub(b[l]);
        let (s2, b2) = s1.overflowing_sub(u64::from(borrow));
        out[l] = s2;
        borrow = b1 || b2;
    }
    (out, borrow)
}

/// `t = a·b` (`a`, `b` of `k` digits, `t` of at least `2k`) by the wide call;
/// each digit of `t` is written before it is read (no clearing pass).
#[inline(always)]
fn mul_digits(a: &[U256], b: &[U256], t: &mut [U256], call: &mut impl Call) -> bool {
    let k = a.len();
    for i in 0..k {
        let mut carry = ZERO;
        for j in 0..k {
            if i == 0 {
                t[j] = ZERO;
            }
            if !call.muladd_fitting(&mut t[i + j], &mut carry, &a[i], &b[j]) {
                return false;
            }
        }
        t[i + k] = carry;
    }
    true
}

/// `t = a²` (`a` of `k` digits, `t` of at least `2k`): the cross products
/// `a_i·a_j` (`i < j`) once by the wide call, doubled in software, then the
/// squares `a_i²` added by the wide call: `k(k + 1)/2` calls instead of `k²`,
/// for `O(k)` more software (a doubling pass, a carry a square): worth it from
/// about 16 digits on ([`SQUARE_FROM_DIGITS`]).
#[inline(always)]
fn sqr_digits(a: &[U256], t: &mut [U256], call: &mut impl Call) -> bool {
    let k = a.len();
    t[0] = ZERO;
    for i in 0..k {
        let mut carry = ZERO;
        for j in i + 1..k {
            if i == 0 {
                t[j] = ZERO;
            }
            if !call.muladd_fitting(&mut t[i + j], &mut carry, &a[i], &a[j]) {
                return false;
            }
        }
        t[i + k] = carry;
    }
    // Double: the cross products' sum is below a²/2, so no bit leaves 2k digits.
    let mut high = 0u64;
    for digit in t[..2 * k].iter_mut() {
        for limb in digit.iter_mut() {
            let next = *limb >> 63;
            *limb = (*limb << 1) | high;
            high = next;
        }
    }
    let mut carry = ZERO;
    for i in 0..k {
        if !call.muladd_fitting(&mut t[2 * i], &mut carry, &a[i], &a[i]) {
            return false;
        }
        let up = carry;
        carry = ZERO;
        if add_digits(&mut t[2 * i + 1..2 * i + 2], &[up]) {
            carry[0] = 1;
        }
    }
    true
}

/// The digit count from which a square is formed by cross products
/// ([`sqr_digits`]) rather than as a product: the calls it saves,
/// `k(k − 1)/2`, outweigh its two software passes, `O(k)`, from about here.
const SQUARE_FROM_DIGITS: usize = 16;

/// `base^exp mod m` for a modulus of two or more digits (`None`: a call the
/// addresses could not take).
fn modexp_digits(base: &[U256], exp: &[u8], m: &[U256], call: &mut impl Call) -> Option<Digits> {
    // Small moduli with their digit count a constant: the loops around each
    // call unroll and lose their bounds checks.
    match m.len() {
        2 => modexp_digits_k::<2>(base, exp, m, call),
        3 => modexp_digits_k::<3>(base, exp, m, call),
        4 => modexp_digits_k::<4>(base, exp, m, call),
        _ => modexp_digits_k::<0>(base, exp, m, call),
    }
}

/// [`modexp_digits`] with `m`'s digit count `K` (`0`: read from `m`).
fn modexp_digits_k<const K: usize>(
    base: &[U256],
    exp: &[u8],
    m: &[U256],
    call: &mut impl Call,
) -> Option<Digits> {
    let k = if K == 0 { m.len() } else { K };
    debug_assert_eq!(m.len(), k);
    let s = top_zeros(&m[k - 1]);
    let mut v = shl_bits(m, s);
    v.truncate(k);
    let w = complement(&v);
    let v_low_zero = v[..k - 1].iter().all(|d| *d == ZERO);
    let Some(first) = exp.iter().position(|&e| e != 0) else {
        // exp = 0: 1 mod m, and m > 1.
        let mut one = vec![ZERO; k];
        one[0] = ONE;
        return Some(one);
    };
    // base mod V, in a buffer that never moves (its address is checked once):
    // the base's digits, at least one zero digit above them, at least k.
    let mut b: Digits = vec![ZERO; (base.len() + 1).max(k)];
    b[..base.len()].copy_from_slice(base);
    // The accumulator in `x[..k]`; a product of two values below V (whose top
    // `k` digits are therefore below V) is formed in `y` and reduced there,
    // and the two buffers trade places.
    let mut x = vec![ZERO; 2 * k];
    let mut y = vec![ZERO; 2 * k];
    // Every call operand below is in one of these buffers or on the stack.
    if !call.buffers_fit(&[&v, &w, &b, &x, &y]) {
        return None;
    }
    if base.len() >= k && !reduce_digits(&mut b, &v, &w, v_low_zero, call) {
        return None;
    }
    b.truncate(k);
    // b ≡ base mod M, as M divides V: a base of 0 or 1 is the answer (M > 1).
    if b[1..].iter().all(|d| *d == ZERO) && (b[0] == ZERO || b[0] == ONE) {
        return Some(b);
    }
    x[..k].copy_from_slice(&b);
    let mut modmul = |x: &[U256], by: Option<&[U256]>, y: &mut [U256]| -> bool {
        // `K` itself, not the captured `k`: the closure is compiled apart from
        // its caller, and only a constant length unrolls its loops.
        let k = if K == 0 { k } else { K };
        let (x, y) = (&x[..k], &mut y[..2 * k]);
        let product = match by {
            Some(by) => mul_digits(x, &by[..k], y, call),
            None if k >= SQUARE_FROM_DIGITS => sqr_digits(x, y, call),
            None => mul_digits(x, x, y, call),
        };
        product && reduce_digits(y, &v[..k], &w[..k], v_low_zero, call)
    };
    let top = exp[first];
    let lead = 7 - top.leading_zeros() as usize;
    let bits = (0..lead).rev().map(|i| top >> i & 1 == 1).chain(
        exp[first + 1..]
            .iter()
            .flat_map(|&e| (0..8).rev().map(move |i| e >> i & 1 == 1)),
    );
    for bit in bits {
        if !modmul(&x[..k], None, &mut y) {
            return None;
        }
        core::mem::swap(&mut x, &mut y);
        if bit {
            if !modmul(&x[..k], Some(&b), &mut y) {
                return None;
            }
            core::mem::swap(&mut x, &mut y);
        }
    }
    x.truncate(k);
    // x < V = M·2^s: x mod M = ((x·2^s) mod V) / 2^s.
    if s > 0 {
        let mut u = shl_bits(&x, s);
        u.push(ZERO);
        if !call.buffers_fit(&[&u]) || !reduce_digits(&mut u, &v, &w, v_low_zero, call) {
            return None;
        }
        u.truncate(k);
        shr_bits(&mut u, s);
        x = u;
    }
    Some(x)
}

/// The zero bits above `d`'s top set bit (`d ≠ 0`).
fn top_zeros(d: &U256) -> u32 {
    let mut z = 0;
    for &limb in d.iter().rev() {
        if limb != 0 {
            return z + limb.leading_zeros();
        }
        z += 64;
    }
    z
}

/// `b^exp mod m` on limbs (`None`: an operand the call could not take).
fn modexp_limbs(b: &U256, exp: &[u8], m: &U256, call: &mut impl Call) -> Option<U256> {
    if *m == ZERO || *m == ONE {
        return Some(ZERO);
    }
    let Some(first) = exp.iter().position(|&e| e != 0) else {
        // exp = 0: 1 mod m, and m > 1.
        return Some(ONE);
    };
    let mut base = *b;
    if !lt(&base, m) && !call.op(&mut base, &ZERO, m, OP_ADD) {
        return None;
    }
    if base == ZERO || base == ONE {
        return Some(base);
    }
    let top = exp[first];
    // The exponent's top bit sets acc = base; every later bit squares, and
    // a set bit multiplies by base.
    let lead = 7 - top.leading_zeros() as usize;
    let mut acc = base;
    let mut step = |acc: &mut U256, bit: bool| -> bool {
        call.square(acc, m) && (!bit || call.op(acc, &base, m, OP_MUL))
    };
    for k in (0..lead).rev() {
        if !step(&mut acc, top >> k & 1 == 1) {
            return None;
        }
    }
    for &e in &exp[first + 1..] {
        for k in (0..8).rev() {
            if !step(&mut acc, e >> k & 1 == 1) {
                return None;
            }
        }
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The call's model, independent of the code under test: the numerator
    /// by schoolbook product or sum, reduced by long division a bit at a time;
    /// each call checked against the executor's refusals (a zero modulus, a
    /// multiply with both operands at or above the modulus), and counted.
    #[derive(Default)]
    struct Model {
        calls: usize,
        refuse_at: Option<usize>,
    }

    fn wide(v: &U256) -> [u64; 8] {
        [v[0], v[1], v[2], v[3], 0, 0, 0, 0]
    }

    fn add8(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
        let mut out = [0u64; 8];
        let mut c = 0u128;
        for i in 0..8 {
            let t = u128::from(a[i]) + u128::from(b[i]) + c;
            out[i] = t as u64;
            c = t >> 64;
        }
        assert_eq!(c, 0);
        out
    }

    fn ge8(a: &[u64; 8], b: &[u64; 8]) -> bool {
        for i in (0..8).rev() {
            if a[i] != b[i] {
                return a[i] > b[i];
            }
        }
        true
    }

    fn sub8(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
        let mut out = [0u64; 8];
        let mut borrow = false;
        for i in 0..8 {
            let (s, b1) = a[i].overflowing_sub(b[i]);
            let (s, b2) = s.overflowing_sub(u64::from(borrow));
            out[i] = s;
            borrow = b1 || b2;
        }
        out
    }

    fn shl1(a: &[u64; 8]) -> [u64; 8] {
        core::array::from_fn(|i| (a[i] << 1) | if i > 0 { a[i - 1] >> 63 } else { 0 })
    }

    fn divrem8(n: &[u64; 8], m: &U256) -> ([u64; 8], U256) {
        // Long division one bit at a time.
        let mut r = [0u64; 8];
        let mut q = [0u64; 8];
        for bit in (0..512).rev() {
            r = shl1(&r);
            r[0] |= (n[bit / 64] >> (bit % 64)) & 1;
            if ge8(&r, &wide(m)) {
                r = sub8(&r, &wide(m));
                q[bit / 64] |= 1 << (bit % 64);
            }
        }
        (q, [r[0], r[1], r[2], r[3]])
    }

    fn rem8(n: &[u64; 8], m: &U256) -> U256 {
        divrem8(n, m).1
    }

    fn mul_wide(a: &U256, b: &U256) -> [u64; 8] {
        let mut out = [0u64; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let t = u128::from(a[i]) * u128::from(b[j]) + u128::from(out[i + j]) + carry;
                out[i + j] = t as u64;
                carry = t >> 64;
            }
            out[i + 4] = carry as u64;
        }
        out
    }

    impl Call for Model {
        fn op(&mut self, x: &mut U256, y: &U256, m: &U256, op: u64) -> bool {
            self.calls += 1;
            if self.refuse_at == Some(self.calls) {
                return false;
            }
            assert_ne!(*m, ZERO, "a call with a zero modulus");
            let n = match op {
                OP_MUL => {
                    assert!(
                        lt(x, m) || lt(y, m),
                        "a multiply with both operands unreduced"
                    );
                    mul_wide(x, y)
                }
                OP_ADD => add8(&wide(x), &wide(y)),
                _ => panic!("an operation this module does not make"),
            };
            *x = rem8(&n, m);
            true
        }

        fn square(&mut self, x: &mut U256, m: &U256) -> bool {
            assert!(lt(x, m), "a square of an unreduced value");
            let y = *x;
            self.op(x, &y, m, OP_MUL)
        }

        fn muladd(&mut self, c: &mut U256, e: &mut U256, x: &U256, y: &U256) -> bool {
            self.calls += 1;
            if self.refuse_at == Some(self.calls) {
                return false;
            }
            let n = add8(&add8(&mul_wide(x, y), &wide(c)), &wide(e));
            *c = [n[0], n[1], n[2], n[3]];
            *e = [n[4], n[5], n[6], n[7]];
            true
        }

        fn div(&mut self, hi: &mut U256, lo: &mut U256, m: &U256) -> bool {
            self.calls += 1;
            if self.refuse_at == Some(self.calls) {
                return false;
            }
            assert_ne!(*m, ZERO, "a divide by zero");
            assert!(
                lt(hi, m),
                "a divide whose quotient needs more than 256 bits"
            );
            let n = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
            let (q, r) = divrem8(&n, m);
            assert!(q[4..].iter().all(|&l| l == 0));
            *hi = [q[0], q[1], q[2], q[3]];
            *lo = r;
            true
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn bytes32(&mut self) -> [u8; 32] {
            let mut out = [0u8; 32];
            let kind = self.next() % 6;
            for (i, b) in out.iter_mut().enumerate() {
                *b = match kind {
                    0 => 0xFF,
                    1 if i < 31 => 0,
                    2 if i < 16 => 0,
                    _ => self.next() as u8,
                };
            }
            out
        }
    }

    /// The EVM's answers, from ethrex's own 256- and 512-bit integers (zero
    /// for a zero modulus or divisor).
    mod evm_answer {
        use super::U256;
        use ethrex_common::{U256 as Word, U512};

        fn limbs512(v: U512) -> U256 {
            assert!(v.0[4..].iter().all(|&l| l == 0));
            [v.0[0], v.0[1], v.0[2], v.0[3]]
        }

        pub fn addmod(a: &U256, b: &U256, m: &U256) -> U256 {
            if Word(*m).is_zero() {
                return [0; 4];
            }
            limbs512((U512::from(Word(*a)) + U512::from(Word(*b))) % U512::from(Word(*m)))
        }

        pub fn mulmod(a: &U256, b: &U256, m: &U256) -> U256 {
            if Word(*m).is_zero() {
                return [0; 4];
            }
            limbs512(Word(*a).full_mul(Word(*b)) % U512::from(Word(*m)))
        }

        pub fn div(a: &U256, b: &U256) -> U256 {
            Word(*a).checked_div(Word(*b)).unwrap_or_default().0
        }

        pub fn rem(a: &U256, b: &U256) -> U256 {
            Word(*a).checked_rem(Word(*b)).unwrap_or_default().0
        }

        /// Two's complement: the magnitude and the sign.
        fn signed(v: &U256) -> (Word, bool) {
            let v = Word(*v);
            if v.bit(255) {
                ((!v).overflowing_add(Word::one()).0, true)
            } else {
                (v, false)
            }
        }

        fn neg(v: Word, negative: bool) -> U256 {
            if negative {
                (!v).overflowing_add(Word::one()).0 .0
            } else {
                v.0
            }
        }

        pub fn sdiv(a: &U256, b: &U256) -> U256 {
            let ((ma, sa), (mb, sb)) = (signed(a), signed(b));
            neg(ma.checked_div(mb).unwrap_or_default(), sa != sb)
        }

        pub fn smod(a: &U256, b: &U256) -> U256 {
            let ((ma, sa), (mb, _)) = (signed(a), signed(b));
            neg(ma.checked_rem(mb).unwrap_or_default(), sa)
        }
    }

    /// Operands at the boundaries the calls and the handlers branch on: zero,
    /// one, two, a limb's and half a limb's edges, the sign bit, all ones, and
    /// `m − 1`, `m`, `m + 1` of each modulus; then random ones of one to four
    /// limbs.
    fn opcode_operands(rng: &mut Rng) -> (Vec<U256>, Vec<U256>) {
        let max = [u64::MAX; 4];
        let sign = [0, 0, 0, 1 << 63];
        let mut moduli = vec![
            ZERO,
            ONE,
            [2, 0, 0, 0],
            [3, 0, 0, 0],
            [u32::MAX as u64, 0, 0, 0],
            [u32::MAX as u64 + 2, 0, 0, 0],
            [u64::MAX, 0, 0, 0],
            [1 << 63, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 0],
            [u64::MAX, u64::MAX, 0, 0],
            [0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0, 0],
            sign,
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX >> 1],
            max,
            [u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX],
        ];
        for limbs in 1..=4 {
            for _ in 0..6 {
                let mut m = ZERO;
                for l in m.iter_mut().take(limbs) {
                    *l = rng.next();
                }
                moduli.push(m);
            }
        }
        let mut operands = vec![
            ZERO,
            ONE,
            [2, 0, 0, 0],
            max,
            sign,
            [u64::MAX, 0, 0, 0],
            [0, 1, 0, 0],
        ];
        let neg = |v: &U256| -> U256 {
            let mut out = [0u64; 4];
            let mut borrow = 0u64;
            for i in 0..4 {
                let (d, b1) = 0u64.overflowing_sub(v[i]);
                let (d, b2) = d.overflowing_sub(borrow);
                out[i] = d;
                borrow = u64::from(b1 || b2);
            }
            out
        };
        for m in moduli.clone() {
            let mut dec = m;
            let mut inc = m;
            // m − 1 and m + 1, wrapping.
            for i in 0..4 {
                let (d, borrow) = dec[i].overflowing_sub(1);
                dec[i] = d;
                if !borrow {
                    break;
                }
            }
            for i in 0..4 {
                let (d, carry) = inc[i].overflowing_add(1);
                inc[i] = d;
                if !carry {
                    break;
                }
            }
            operands.extend([dec, m, inc, neg(&m)]);
        }
        for limbs in 1..=4 {
            for _ in 0..4 {
                let mut v = ZERO;
                for l in v.iter_mut().take(limbs) {
                    *l = rng.next();
                }
                operands.push(v);
            }
        }
        (moduli, operands)
    }

    /// ★ The six opcode hooks answer the EVM's result on every boundary and
    /// random operand: ADDMOD with its 257-bit sum and both operands
    /// unreduced, MULMOD with either, both or neither operand below the
    /// modulus, DIV and MOD by divisors of one to four limbs, SDIV and SMOD on
    /// the same words read as two's complement. A zero modulus makes no call;
    /// each hook makes at most its calls (one, MULMOD two), none for the
    /// divisions a few instructions answer; and a refused call leaves the
    /// opcode to the interpreter (`None`), never a wrong answer.
    #[test]
    fn opcode_hooks_are_the_evms() {
        let mut rng = Rng(0x0DD_5EED);
        let (moduli, operands) = opcode_operands(&mut rng);
        let mut checked = 0usize;
        for m in &moduli {
            for (i, a) in operands.iter().enumerate() {
                // Every operand as `a`; a stride of them as `b`, so the run stays short.
                for b in operands.iter().skip(i % 7).step_by(7) {
                    checked += 1;
                    let mut model = Model::default();
                    assert_eq!(
                        addmod_le(a, b, m, &mut model),
                        Some(evm_answer::addmod(a, b, m)),
                        "addmod {a:x?} {b:x?} {m:x?}"
                    );
                    assert!(model.calls <= usize::from(*m != ZERO));

                    let mut model = Model::default();
                    assert_eq!(
                        mulmod_le(a, b, m, &mut model),
                        Some(evm_answer::mulmod(a, b, m)),
                        "mulmod {a:x?} {b:x?} {m:x?}"
                    );
                    assert!(model.calls <= if *m == ZERO { 0 } else { 2 });

                    let mut model = Model::default();
                    assert_eq!(
                        div_le(a, m, &mut model),
                        Some(evm_answer::div(a, m)),
                        "div {a:x?} {m:x?}"
                    );
                    assert!(model.calls <= usize::from(!division_is_cheap(a, m)));

                    let mut model = Model::default();
                    assert_eq!(
                        rem_le(a, m, &mut model),
                        Some(evm_answer::rem(a, m)),
                        "rem {a:x?} {m:x?}"
                    );
                    assert!(model.calls <= usize::from(!division_is_cheap(a, m)));

                    // The signed forms on the same words read as two's complement.
                    let mut model = Model::default();
                    assert_eq!(
                        sdiv_le(a, m, &mut model),
                        Some(evm_answer::sdiv(a, m)),
                        "sdiv {a:x?} {m:x?}"
                    );
                    assert!(model.calls <= 1);
                    let mut model = Model::default();
                    assert_eq!(
                        smod_le(a, m, &mut model),
                        Some(evm_answer::smod(a, m)),
                        "smod {a:x?} {m:x?}"
                    );
                    assert!(model.calls <= 1);

                    for at in 1..=2 {
                        let refusing = || Model {
                            calls: 0,
                            refuse_at: Some(at),
                        };
                        let ok = |got: Option<U256>, want: U256| got.is_none() || got == Some(want);
                        assert!(ok(
                            addmod_le(a, b, m, &mut refusing()),
                            evm_answer::addmod(a, b, m)
                        ));
                        assert!(ok(
                            mulmod_le(a, b, m, &mut refusing()),
                            evm_answer::mulmod(a, b, m)
                        ));
                        assert!(ok(div_le(a, m, &mut refusing()), evm_answer::div(a, m)));
                        assert!(ok(rem_le(a, m, &mut refusing()), evm_answer::rem(a, m)));
                        assert!(ok(sdiv_le(a, m, &mut refusing()), evm_answer::sdiv(a, m)));
                        assert!(ok(smod_le(a, m, &mut refusing()), evm_answer::smod(a, m)));
                    }
                }
            }
        }
        assert!(checked > 10_000, "{checked}");
    }

    /// Runs EVM bytecode through ethrex's interpreter (levm) with a chosen
    /// provider: one transaction calling a contract that holds the code.
    mod evm {
        use std::sync::Arc;

        use ethrex_common::types::{
            Account, AccountState, ChainConfig, Code, CodeMetadata, EIP1559Transaction, Fork,
            Transaction, TxKind,
        };
        use ethrex_common::{constants::EMPTY_TRIE_HASH, Address, Bytes, H256, U256};
        use ethrex_crypto::Crypto;
        use ethrex_levm::db::{gen_db::GeneralizedDatabase, Database};
        use ethrex_levm::environment::{EVMConfig, Environment};
        use ethrex_levm::errors::{DatabaseError, TxResult};
        use ethrex_levm::tracing::LevmCallTracer;
        use ethrex_levm::vm::{VMType, VM};

        /// Every account comes from the cache the database is built with.
        struct Empty;

        impl Database for Empty {
            fn get_account_state(&self, _: Address) -> Result<AccountState, DatabaseError> {
                Ok(AccountState {
                    storage_root: *EMPTY_TRIE_HASH,
                    ..Default::default()
                })
            }
            fn get_storage_value(&self, _: Address, _: H256) -> Result<U256, DatabaseError> {
                Ok(U256::zero())
            }
            fn get_block_hash(&self, _: u64) -> Result<H256, DatabaseError> {
                Ok(H256::zero())
            }
            fn get_chain_config(&self) -> Result<ChainConfig, DatabaseError> {
                Ok(ChainConfig::default())
            }
            fn get_account_code(&self, _: H256) -> Result<Code, DatabaseError> {
                Ok(Code::default())
            }
            fn get_code_metadata(&self, _: H256) -> Result<CodeMetadata, DatabaseError> {
                Ok(CodeMetadata { length: 0 })
            }
        }

        /// What the transaction did: whether it succeeded, its output, and
        /// the gas it used.
        #[derive(Debug, PartialEq, Eq)]
        pub struct Run {
            pub success: bool,
            pub output: Vec<u8>,
            pub gas_used: u64,
        }

        /// One transaction of `gas` gas calling `code`, under Osaka.
        pub fn run(code: &[u8], gas: u64, crypto: &dyn Crypto) -> Run {
            let fork = Fork::Osaka;
            let sender = Address::from_low_u64_be(0x5E4D);
            let contract = Address::from_low_u64_be(0xC0DE);
            let accounts = [
                (
                    sender,
                    Account::new(U256::from(u64::MAX), Code::default(), 0, Default::default()),
                ),
                (
                    contract,
                    Account::new(
                        U256::zero(),
                        Code::from_bytecode(Bytes::copy_from_slice(code), crypto),
                        1,
                        Default::default(),
                    ),
                ),
            ]
            .into_iter()
            .collect();
            let mut db = GeneralizedDatabase::new_with_account_state(Arc::new(Empty), accounts);
            let env = Environment {
                origin: sender,
                gas_limit: gas,
                config: EVMConfig::new(fork, EVMConfig::canonical_values(fork)),
                block_number: 1,
                coinbase: Address::from_low_u64_be(0xCCC),
                timestamp: 1000,
                prev_randao: Some(H256::zero()),
                difficulty: U256::zero(),
                slot_number: U256::zero(),
                chain_id: U256::from(1),
                base_fee_per_gas: U256::from(7),
                base_blob_fee_per_gas: U256::from(1),
                gas_price: U256::from(7),
                block_excess_blob_gas: None,
                block_blob_gas_used: None,
                tx_blob_hashes: vec![],
                tx_max_priority_fee_per_gas: Some(U256::zero()),
                tx_max_fee_per_gas: Some(U256::from(7)),
                tx_max_fee_per_blob_gas: None,
                tx_nonce: 0,
                block_gas_limit: 1 << 30,
                is_privileged: false,
                fee_token: None,
                disable_balance_check: false,
                disable_nonce_check: false,
                is_system_call: false,
            };
            let tx = Transaction::EIP1559Transaction(EIP1559Transaction {
                chain_id: 1,
                nonce: 0,
                to: TxKind::Call(contract),
                gas_limit: gas,
                max_fee_per_gas: 7,
                max_priority_fee_per_gas: 0,
                ..Default::default()
            });
            let report = VM::new(
                env,
                &mut db,
                &tx,
                LevmCallTracer::disabled(),
                VMType::L1,
                crypto,
                None,
            )
            .and_then(|mut vm| vm.execute())
            .expect("the transaction executes");
            Run {
                success: matches!(report.result, TxResult::Success),
                output: report.output.to_vec(),
                gas_used: report.gas_used,
            }
        }
    }

    /// ethrex's interpreter alone: every hook at its default.
    #[derive(Debug)]
    struct Interpreter;

    impl Crypto for Interpreter {}

    /// The provider's hooks on the call's model, counting the calls.
    #[derive(Default)]
    struct Counted(std::sync::Mutex<Model>);

    impl core::fmt::Debug for Counted {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("Counted")
        }
    }

    impl Counted {
        fn calls(&self) -> usize {
            self.0.lock().unwrap().calls
        }
    }

    impl Crypto for Counted {
        fn addmod256_le(&self, a: &U256, b: &U256, m: &U256) -> Option<U256> {
            addmod_le(a, b, m, &mut *self.0.lock().unwrap())
        }
        fn mulmod256_le(&self, a: &U256, b: &U256, m: &U256) -> Option<U256> {
            mulmod_le(a, b, m, &mut *self.0.lock().unwrap())
        }
        fn div256_le(&self, a: &U256, b: &U256) -> Option<U256> {
            div_le(a, b, &mut *self.0.lock().unwrap())
        }
        fn rem256_le(&self, a: &U256, b: &U256) -> Option<U256> {
            rem_le(a, b, &mut *self.0.lock().unwrap())
        }
        fn sdiv256_le(&self, a: &U256, b: &U256) -> Option<U256> {
            sdiv_le(a, b, &mut *self.0.lock().unwrap())
        }
        fn smod256_le(&self, a: &U256, b: &U256) -> Option<U256> {
            smod_le(a, b, &mut *self.0.lock().unwrap())
        }
    }

    const ADDMOD: u8 = 0x08;
    const MULMOD: u8 = 0x09;
    const DIV: u8 = 0x04;
    const SDIV: u8 = 0x05;
    const MOD: u8 = 0x06;
    const SMOD: u8 = 0x07;

    /// `op(operands…)` with the first operand on top, its result returned as
    /// 32 bytes: `PUSH32`s, the opcode, `PUSH0 MSTORE PUSH1 32 PUSH0 RETURN`.
    fn opcode_program(op: u8, operands: &[U256]) -> Vec<u8> {
        let mut code = Vec::new();
        for v in operands.iter().rev() {
            code.push(0x7f);
            code.extend_from_slice(&be_bytes(v));
        }
        code.extend_from_slice(&[op, 0x5f, 0x52, 0x60, 0x20, 0x5f, 0xf3]);
        code
    }

    /// The opcode through levm with the provider's hooks and with the
    /// interpreter alone: same success, output and gas. Returns the hooks'
    /// calls.
    fn same_as_the_interpreter(op: u8, operands: &[U256], gas: u64) -> usize {
        let code = opcode_program(op, operands);
        let counted = Counted::default();
        let hooked = evm::run(&code, gas, &counted);
        let plain = evm::run(&code, gas, &Interpreter);
        assert_eq!(hooked, plain, "opcode {op:#x} on {operands:x?}");
        counted.calls()
    }

    /// ★ At a zero modulus or divisor (and ADDMOD at modulus one) each of
    /// ADDMOD, MULMOD, DIV, SDIV, MOD and SMOD returns zero with the
    /// interpreter's gas and makes no call; out of gas at the opcode, no call
    /// either.
    #[test]
    fn opcode_hooks_make_no_call_at_modulus_zero() {
        let max = [u64::MAX; 4];
        let wide = [7, 7, 7, 7];
        let zero_output = vec![0u8; 32];
        for (op, operands) in [
            (ADDMOD, vec![max, max, ZERO]),
            (ADDMOD, vec![max, max, ONE]),
            (ADDMOD, vec![wide, max, ONE]),
            (MULMOD, vec![max, max, ZERO]),
            (DIV, vec![max, ZERO]),
            (SDIV, vec![max, ZERO]),
            (SDIV, vec![[0, 0, 0, 1 << 63], ZERO]),
            (MOD, vec![max, ZERO]),
            (SMOD, vec![max, ZERO]),
            (SMOD, vec![[0, 0, 0, 1 << 63], ZERO]),
        ] {
            let code = opcode_program(op, &operands);
            let counted = Counted::default();
            let run = evm::run(&code, 100_000, &counted);
            assert!(run.success, "{op:#x}");
            assert_eq!(run.output, zero_output, "{op:#x}");
            assert_eq!(run, evm::run(&code, 100_000, &Interpreter), "{op:#x}");
            assert_eq!(
                counted.calls(),
                0,
                "opcode {op:#x} at a zero modulus made a call"
            );
        }
        // Out of gas at the opcode: the intrinsic 21,000 and the pushes (3 a
        // push) are paid, the opcode's 8 (ADDMOD, MULMOD) or 5 is not. The
        // operands are ones that take a call once the gas is there.
        let two_limbs = [5, 1, 0, 0];
        for (op, operands, opgas) in [
            (ADDMOD, vec![max, max, wide], 8),
            (MULMOD, vec![max, max, wide], 8),
            (DIV, vec![wide, two_limbs], 5),
            (SDIV, vec![wide, two_limbs], 5),
            (MOD, vec![wide, two_limbs], 5),
            (SMOD, vec![wide, two_limbs], 5),
        ] {
            let gas = 21_000 + 3 * operands.len() as u64 + opgas - 1;
            let code = opcode_program(op, &operands);
            let counted = Counted::default();
            let run = evm::run(&code, gas, &counted);
            assert!(!run.success, "{op:#x}");
            assert_eq!(run.gas_used, gas, "{op:#x}");
            assert_eq!(run, evm::run(&code, gas, &Interpreter), "{op:#x}");
            assert_eq!(counted.calls(), 0, "opcode {op:#x} out of gas made a call");
            // With its gas, it runs, with one call or more.
            assert!(
                same_as_the_interpreter(op, &operands, 100_000) > 0,
                "{op:#x}"
            );
        }
    }

    /// ★ ADDMOD, MULMOD, DIV, SDIV, MOD and SMOD through ethrex's handlers
    /// with the provider's hooks give the interpreter's output and gas on the
    /// boundary operands (signed extremes for SDIV and SMOD: −2^255, −1,
    /// 2^255 − 1), and the nontrivial ones go through a call.
    #[test]
    fn opcode_hooks_through_levm_are_the_interpreters() {
        let mut rng = Rng(0x1E7_0DD5);
        let (moduli, mut operands) = opcode_operands(&mut rng);
        operands.extend([
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX >> 1],
            [1, 0, 0, 1 << 63],
        ]);
        let mut calls = 0;
        for (k, m) in moduli.iter().enumerate() {
            for a in operands.iter().skip(k % 5).step_by(5) {
                let b = &operands[(k * 7).wrapping_add(a[0] as usize) % operands.len()];
                for op in [DIV, SDIV, MOD, SMOD] {
                    calls += same_as_the_interpreter(op, &[*a, *m], 100_000);
                }
                for op in [ADDMOD, MULMOD] {
                    calls += same_as_the_interpreter(op, &[*a, *b, *m], 100_000);
                }
            }
        }
        assert!(calls > 1_000, "{calls}");
    }

    #[test]
    fn limbs_round_trip() {
        let mut rng = Rng(3);
        for _ in 0..100 {
            let b = rng.bytes32();
            assert_eq!(be_bytes(&limbs_be(&b)), b);
        }
        let mut one = [0u8; 32];
        one[31] = 1;
        assert_eq!(limbs_be(&one), ONE);
    }

    /// ★ `mulmod256` through the call is ethrex's software answer on random
    /// and edge operands (`m` zero, one, all ones; `a`, `b` above, at and below
    /// `m`), making one or two calls, never one the executor refuses; and a
    /// call the addresses cannot take falls back to the same answer.
    #[test]
    fn mulmod256_is_ethrexs() {
        let mut rng = Rng(0xC0FF_EE11);
        let mut cases = Vec::new();
        let ff = [0xFFu8; 32];
        let mut one = [0u8; 32];
        one[31] = 1;
        for (a, b, m) in [
            (ff, ff, ff),
            (ff, ff, one),
            (one, ff, [0; 32]),
            (ff, one, ff),
            ([0; 32], ff, ff),
        ] {
            cases.push((a, b, m));
        }
        for _ in 0..3000 {
            cases.push((rng.bytes32(), rng.bytes32(), rng.bytes32()));
        }
        for (a, b, m) in cases {
            let want = Software.mulmod256(&a, &b, &m);
            let mut model = Model::default();
            assert_eq!(
                mulmod256(&a, &b, &m, &mut model),
                want,
                "{a:x?} {b:x?} {m:x?}"
            );
            assert!(model.calls <= 2);
            for at in 1..=2 {
                let mut refusing = Model {
                    calls: 0,
                    refuse_at: Some(at),
                };
                assert_eq!(mulmod256(&a, &b, &m, &mut refusing), want);
            }
        }
    }

    /// ★ MODEXP through the call is ethrex's software answer, padded to the
    /// modulus's length, on random operands of 0..=40 bytes (moduli with
    /// leading zero bytes, zero exponents, zero and one moduli, bases above
    /// the modulus); larger operands are ethrex's own; a refused call falls
    /// back to the same answer.
    #[test]
    fn modexp_is_ethrexs() {
        let mut rng = Rng(0xBEEF);
        let slice = |rng: &mut Rng, max: usize| -> Vec<u8> {
            let len = (rng.next() % (max as u64 + 1)) as usize;
            let lead = (rng.next() % 4) as usize;
            (0..len)
                .map(|i| if i < lead { 0 } else { rng.next() as u8 })
                .collect()
        };
        for i in 0..1500 {
            let base = slice(&mut rng, 40);
            let exp = slice(&mut rng, if i % 10 == 0 { 40 } else { 4 });
            let modulus = match i % 7 {
                0 => vec![0, 0, 1],
                1 => vec![],
                2 => vec![0; 5],
                _ => slice(&mut rng, 40),
            };
            let want = Software.modexp(&base, &exp, &modulus).unwrap();
            let mut model = Model::default();
            let got = modexp(&base, &exp, &modulus, &mut model).unwrap();
            assert_eq!(got, want, "{base:x?} ^ {exp:x?} mod {modulus:x?}");
            let small = |v: &[u8]| v.iter().rev().skip(1).all(|&b| b == 0) && v.last() <= Some(&1);
            if small(&modulus) || exp.iter().all(|&e| e == 0) || small(&base) {
                assert_eq!(model.calls, 0, "{base:x?} ^ {exp:x?} mod {modulus:x?}");
            }
            if model.calls > 1 {
                let mut refusing = Model {
                    calls: 0,
                    refuse_at: Some(model.calls),
                };
                assert_eq!(modexp(&base, &exp, &modulus, &mut refusing).unwrap(), want);
            }
        }
    }

    /// ★ MODEXP with moduli of 2 to 5 digits (33..=160 bytes: odd, even,
    /// normalized and with a small top digit, leading zero bytes) and bases of
    /// any length is ethrex's answer through the wide and divide calls; a
    /// refused call at any point falls back to the same answer.
    #[test]
    fn modexp_over_many_digits_is_ethrexs() {
        let mut rng = Rng(0x5EED);
        let bytes = |rng: &mut Rng, len: usize| -> Vec<u8> {
            (0..len).map(|_| rng.next() as u8).collect::<Vec<u8>>()
        };
        for i in 0..300 {
            let mlen = 33 + (rng.next() % 128) as usize;
            let mut modulus = bytes(&mut rng, mlen);
            match i % 5 {
                0 => modulus[0] |= 0x80,
                1 => modulus[0] = 1,
                2 => *modulus.last_mut().unwrap() &= 0xFE,
                3 => modulus.insert(0, 0),
                _ => {}
            }
            let blen = (rng.next() % 200) as usize;
            let base = bytes(&mut rng, blen);
            let elen = if i % 7 == 0 {
                32
            } else {
                (rng.next() % 3) as usize
            };
            let exp = bytes(&mut rng, elen);
            let want = Software.modexp(&base, &exp, &modulus).unwrap();
            let mut model = Model::default();
            let got = modexp_calls(&base, &exp, &modulus, &mut model);
            assert_eq!(got, Some(want.clone()), "case {i}: {mlen}-byte modulus");
            if i % 10 == 0 && model.calls > 1 {
                let at = 1 + (rng.next() as usize) % model.calls;
                let mut refusing = Model {
                    calls: 0,
                    refuse_at: Some(at),
                };
                assert_eq!(modexp(&base, &exp, &modulus, &mut refusing).unwrap(), want);
            }
        }
    }

    /// ★ MODEXP at the digit counts the tests above do not reach, each
    /// ethrex's answer through the calls: moduli of 6 to 15 digits (161 to
    /// 480 bytes), 17 digits and more (from 513 bytes the squares go through
    /// `sqr_digits`) with a long exponent, and a modulus over 1,024 bytes.
    #[test]
    fn modexp_from_six_digits_up_is_ethrexs() {
        let mut rng = Rng(0x6D16);
        let bytes = |rng: &mut Rng, len: usize| -> Vec<u8> {
            (0..len).map(|_| rng.next() as u8).collect::<Vec<u8>>()
        };
        let mut cases: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = vec![
            (vec![7; 300], vec![0xFF; 40], vec![0xC3; 513]),
            (vec![5; 200], vec![3], vec![0x9D; 300]),
        ];
        for digits in 6..=15usize {
            let mlen = 32 * digits - (rng.next() % 32) as usize;
            let mut modulus = bytes(&mut rng, mlen);
            modulus[0] |= 1;
            let blen = (rng.next() % 600) as usize;
            let elen = 1 + (rng.next() % 3) as usize;
            cases.push((bytes(&mut rng, blen), bytes(&mut rng, elen), modulus));
        }
        let mut long = bytes(&mut rng, 1100);
        long[0] |= 0x80;
        cases.push((bytes(&mut rng, 50), vec![0x01, 0x01], long));
        for (base, exp, modulus) in &cases {
            assert!(digits_be(modulus).len() > 1, "the many-digit path");
            let want = Software.modexp(base, exp, modulus).ok();
            let mut model = Model::default();
            let got = modexp_calls(base, exp, modulus, &mut model);
            assert_eq!(
                got,
                want,
                "{}-byte base ^ {}-byte exponent mod a {}-byte modulus",
                base.len(),
                exp.len(),
                modulus.len()
            );
            assert!(want.is_some(), "{}-byte modulus", modulus.len());
            assert!(model.calls > 0, "{}-byte modulus: the calls", modulus.len());
        }
    }

    /// A modexp step of `k` digits costs `k²` multiply-adds for its product (a
    /// square too, below `SQUARE_FROM_DIGITS`; `k(k + 1)/2` from there) and `k`
    /// divides and `k²` multiply-adds for its reduction; squares agree with
    /// products.
    #[test]
    fn a_step_costs_its_calls() {
        for k in [2usize, 3, 5, SQUARE_FROM_DIGITS + 1] {
            let mut modulus = vec![0xA5u8; 32 * k];
            modulus[0] = 0xF1;
            let mut model = Model::default();
            // exp = 2: one squaring after the top bit.
            modexp(&[3], &[2], &modulus, &mut model).unwrap();
            let square = if k >= SQUARE_FROM_DIGITS {
                k * (k + 1) / 2
            } else {
                k * k
            };
            assert_eq!(model.calls, square + k + k * k, "k = {k}");
            // exp = 3: a squaring and a product.
            let mut model = Model::default();
            modexp(&[3], &[3], &modulus, &mut model).unwrap();
            assert_eq!(model.calls, square + k * k + 2 * (k + k * k), "k = {k}");
        }
        let mut rng = Rng(9);
        for k in 1..6 {
            let a: Digits = (0..k)
                .map(|_| core::array::from_fn(|_| rng.next()))
                .collect();
            let (mut s1, mut s2) = (vec![ZERO; 2 * k], vec![ZERO; 2 * k]);
            assert!(sqr_digits(&a, &mut s1, &mut Model::default()));
            assert!(mul_digits(&a, &a, &mut s2, &mut Model::default()));
            assert_eq!(s1, s2, "k = {k}");
        }
        let max: Digits = vec![[u64::MAX; 4]; 4];
        let (mut s1, mut s2) = (vec![ZERO; 8], vec![ZERO; 8]);
        assert!(sqr_digits(&max, &mut s1, &mut Model::default()));
        assert!(mul_digits(&max, &max, &mut s2, &mut Model::default()));
        assert_eq!(s1, s2);
    }

    /// `bytes` as one big-endian string of the digits, most significant first.
    fn digits_to_be(d: &[U256]) -> Vec<u8> {
        d.iter().rev().flat_map(be_bytes).collect()
    }

    /// ★ The reduction's two rare branches against ethrex's `u mod v` (MODEXP
    /// with exponent 1): a window whose top digit equals the divisor's (no
    /// divide call, `q̂ = B − 1`), and divisors whose digits below the top are
    /// all zero (nothing below the top to take away), at 2 to 4 digits.
    #[test]
    fn the_reductions_rare_branches_are_ethrexs() {
        let mut rng = Rng(77);
        let digit = |rng: &mut Rng| -> U256 { core::array::from_fn(|_| rng.next()) };
        for n in 2..5 {
            for case in 0..200 {
                let mut v: Digits = (0..n).map(|_| digit(&mut rng)).collect();
                v[n - 1][3] |= 1 << 63;
                if case % 2 == 1 {
                    for d in &mut v[..n - 1] {
                        *d = ZERO;
                    }
                }
                let w = complement(&v);
                // u: 2n digits, its top digit v's top and the rest of its top
                // n digits zero (below v, whose lower digits are not all
                // zero here: with them zero the window's top never equals
                // v's), or a top digit below v's.
                let mut u: Digits = (0..2 * n).map(|_| digit(&mut rng)).collect();
                if case % 4 == 0 {
                    u[2 * n - 1] = v[n - 1];
                    u[2 * n - 2] = ZERO;
                    for d in &mut u[n..2 * n - 2] {
                        *d = ZERO;
                    }
                } else {
                    u[2 * n - 1][3] &= !(1 << 63);
                }
                let want = Software
                    .modexp(&digits_to_be(&u), &[1], &digits_to_be(&v))
                    .unwrap();
                let v_low_zero = v[..n - 1].iter().all(|d| *d == ZERO);
                let mut got = u.clone();
                assert!(reduce_digits(
                    &mut got,
                    &v,
                    &w,
                    v_low_zero,
                    &mut Model::default()
                ));
                assert_eq!(digits_to_be(&got[..n]), want, "n = {n}, case {case}");
            }
        }
        // A modulus whose normalized digits below the top are zero.
        let mut modulus = vec![0u8; 33];
        modulus[0] = 0x80;
        let want = Software.modexp(&[7; 40], &[0xFF; 8], &modulus).unwrap();
        assert_eq!(
            modexp(&[7; 40], &[0xFF; 8], &modulus, &mut Model::default()).unwrap(),
            want
        );
    }

    /// ★ MODEXP's known answers make no call past the base's reduction, at
    /// one digit and at many (a 1,024-byte modulus, a 32-byte all-ones
    /// exponent): a modulus of 0 or 1, a zero exponent, a base of 0 or 1, a
    /// base that reduces to 0 or 1 (one divide a digit). Each is ethrex's
    /// answer at the modulus's length.
    #[test]
    fn modexp_answers_the_known_cases_without_the_loop() {
        let ones = [0xFFu8; 32];
        let mut big = vec![0x5Au8; 1024];
        big[0] = 0xC1;
        let mut one_digit = vec![0x5Au8; 32];
        one_digit[0] = 0xC1;
        let plus_one = |m: &[u8]| -> Vec<u8> {
            let mut v = m.to_vec();
            for b in v.iter_mut().rev() {
                let (sum, carry) = b.overflowing_add(1);
                *b = sum;
                if !carry {
                    break;
                }
            }
            v
        };
        // (base, exponent, modulus, the calls it makes).
        type Case = (Vec<u8>, Vec<u8>, Vec<u8>, usize);
        let cases: Vec<Case> = vec![
            (vec![7; 40], ones.to_vec(), vec![0, 0, 1], 0),
            (vec![7; 40], ones.to_vec(), vec![0; 33], 0),
            (vec![7; 40], vec![0, 0], one_digit.clone(), 0),
            (vec![7; 40], vec![0, 0], big.clone(), 0),
            (vec![0; 3], ones.to_vec(), one_digit.clone(), 0),
            (vec![0, 1], ones.to_vec(), one_digit.clone(), 0),
            (vec![], ones.to_vec(), big.clone(), 0),
            (vec![1], ones.to_vec(), big.clone(), 0),
            // One divide for the one-digit base; Knuth's reduction of a
            // 32-digit base by the 32-digit V = M (its top bit set): one divide
            // and 32 wide calls.
            (plus_one(&one_digit), ones.to_vec(), one_digit.clone(), 1),
            (big.clone(), ones.to_vec(), big.clone(), 1 + 32),
        ];
        for (base, exp, modulus, calls) in &cases {
            let want = Software.modexp(base, exp, modulus).unwrap();
            let mut model = Model::default();
            let got = modexp_calls(base, exp, modulus, &mut model);
            let label = format!(
                "{}-byte base ^ {}-byte exponent mod a {}-byte modulus",
                base.len(),
                exp.len(),
                modulus.len()
            );
            assert_eq!(got, Some(want), "{label}");
            assert_eq!(model.calls, *calls, "{label}: the calls");
        }
    }

    /// A 256-bit exponent costs about 1.5 calls a bit.
    #[test]
    fn modexp_calls_a_bit() {
        let m = [0xFFu8; 32];
        let exp = [0xFFu8; 32];
        let mut model = Model::default();
        modexp(&[7], &exp, &m, &mut model).unwrap();
        // 255 squares and 255 multiplies.
        assert_eq!(model.calls, 510);
        let mut model = Model::default();
        let mut exp = [0u8; 32];
        exp[0] = 0x80;
        modexp(&[7], &exp, &m, &mut model).unwrap();
        assert_eq!(model.calls, 255);
    }
}
