//! ziskethone's little-endian U256 ABI (`../include/zkvm_u256_le.h`), the
//! arithmetic its evmone patch calls. ADDMOD, MULMOD, DIV, MOD, SDIV and SMOD
//! are the Rust guest's opcode hooks (`addmod256_le` ... `smod256_le`: one
//! ARITH256 call each, or a few instructions for the cheap divisions); add,
//! sub, mul and exp are plain wrapping limb arithmetic, as the Rust guest's
//! interpreter does them. When a hook declines (operands the call cannot
//! take), the software here answers. EVM semantics throughout: a zero divisor
//! or modulus gives zero, `−2^255 / −1` wraps. Every function reads its
//! operands before it writes, so results may alias inputs; always `EOK`.

use ethrex_crypto::Crypto;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;

use super::EOK;

type U256 = [u64; 4];
const ZERO: U256 = [0; 4];

unsafe fn ld(p: *const u64) -> U256 {
    unsafe { core::ptr::read_unaligned(p.cast()) }
}

unsafe fn st(p: *mut u64, v: U256) {
    unsafe { core::ptr::write_unaligned(p.cast(), v) }
}

fn add(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = ZERO;
    let mut carry = false;
    for i in 0..4 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(u64::from(carry));
        out[i] = s;
        carry = c1 | c2;
    }
    (out, carry)
}

fn sub(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = ZERO;
    let mut borrow = false;
    for i in 0..4 {
        let (d, b1) = a[i].overflowing_sub(b[i]);
        let (d, b2) = d.overflowing_sub(u64::from(borrow));
        out[i] = d;
        borrow = b1 | b2;
    }
    (out, borrow)
}

/// `a · b mod 2^256`.
fn mul(a: &U256, b: &U256) -> U256 {
    let mut out = ZERO;
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 - i {
            let t = u128::from(a[i]) * u128::from(b[j]) + u128::from(out[i + j]) + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
    }
    out
}

fn lt(a: &U256, b: &U256) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

fn negate(v: &U256) -> U256 {
    sub(&ZERO, v).0
}

fn magnitude(v: &U256) -> (U256, bool) {
    if v[3] >> 63 == 1 {
        (negate(v), true)
    } else {
        (*v, false)
    }
}

/// `(a / b, a mod b)` by shift and subtract; `(0, 0)` for `b = 0`. The
/// fallback for a hook that declines, never the common path.
fn divrem(a: &U256, b: &U256) -> (U256, U256) {
    if *b == ZERO {
        return (ZERO, ZERO);
    }
    let mut q = ZERO;
    let mut r = ZERO;
    for bit in (0..256).rev() {
        let top = r[3] >> 63;
        for i in (1..4).rev() {
            r[i] = (r[i] << 1) | (r[i - 1] >> 63);
        }
        r[0] = (r[0] << 1) | ((a[bit / 64] >> (bit % 64)) & 1);
        if top == 1 || !lt(&r, b) {
            r = sub(&r, b).0;
            q[bit / 64] |= 1 << (bit % 64);
        }
    }
    (q, r)
}

fn soft_sdiv(a: &U256, b: &U256) -> U256 {
    let ((ma, na), (mb, nb)) = (magnitude(a), magnitude(b));
    let q = divrem(&ma, &mb).0;
    if na != nb { negate(&q) } else { q }
}

fn soft_smod(a: &U256, b: &U256) -> U256 {
    let ((ma, na), (mb, _)) = (magnitude(a), magnitude(b));
    let r = divrem(&ma, &mb).1;
    if na { negate(&r) } else { r }
}

fn soft_addmod(a: &U256, b: &U256, m: &U256) -> U256 {
    if *m == ZERO {
        return ZERO;
    }
    let (x, y) = (divrem(a, m).1, divrem(b, m).1);
    let (s, carry) = add(&x, &y);
    if carry || !lt(&s, m) { sub(&s, m).0 } else { s }
}

fn div(a: &U256, b: &U256) -> U256 {
    LambdaVmEcsmCrypto
        .div256_le(a, b)
        .unwrap_or_else(|| divrem(a, b).0)
}

fn rem(a: &U256, b: &U256) -> U256 {
    LambdaVmEcsmCrypto
        .rem256_le(a, b)
        .unwrap_or_else(|| divrem(a, b).1)
}

fn sdiv(a: &U256, b: &U256) -> U256 {
    LambdaVmEcsmCrypto
        .sdiv256_le(a, b)
        .unwrap_or_else(|| soft_sdiv(a, b))
}

fn smod(a: &U256, b: &U256) -> U256 {
    LambdaVmEcsmCrypto
        .smod256_le(a, b)
        .unwrap_or_else(|| soft_smod(a, b))
}

fn be(v: &U256) -> [u8; 32] {
    let mut out = [0; 32];
    for i in 0..4 {
        out[8 * (3 - i)..8 * (4 - i)].copy_from_slice(&v[i].to_be_bytes());
    }
    out
}

fn from_be(b: &[u8; 32]) -> U256 {
    core::array::from_fn(|i| u64::from_be_bytes(b[8 * (3 - i)..8 * (4 - i)].try_into().unwrap()))
}

fn addmod(a: &U256, b: &U256, m: &U256) -> U256 {
    LambdaVmEcsmCrypto
        .addmod256_le(a, b, m)
        .unwrap_or_else(|| soft_addmod(a, b, m))
}

/// The big-endian MULMOD: the same calls, with ethrex's software behind them.
fn soft_mulmod(a: &U256, b: &U256, m: &U256) -> U256 {
    from_be(&LambdaVmEcsmCrypto.mulmod256(&be(a), &be(b), &be(m)))
}

fn mulmod(a: &U256, b: &U256, m: &U256) -> U256 {
    LambdaVmEcsmCrypto
        .mulmod256_le(a, b, m)
        .unwrap_or_else(|| soft_mulmod(a, b, m))
}

/// `base^exponent mod 2^256`, square and multiply from the top bit.
fn exp(base: &U256, exponent: &U256) -> U256 {
    let mut acc: U256 = [1, 0, 0, 0];
    let Some(top) = (0..4).rev().find(|&i| exponent[i] != 0) else {
        return acc;
    };
    for bit in (0..64 * top + 64 - exponent[top].leading_zeros() as usize).rev() {
        acc = mul(&acc, &acc);
        if (exponent[bit / 64] >> (bit % 64)) & 1 == 1 {
            acc = mul(&acc, base);
        }
    }
    acc
}

macro_rules! binary {
    ($name:ident, $f:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(a: *const u64, b: *const u64, result: *mut u64) -> i32 {
            super::lambda_accel_init();
            let (a, b) = unsafe { (ld(a), ld(b)) };
            unsafe { st(result, $f(&a, &b)) };
            EOK
        }
    };
}

macro_rules! modular {
    ($name:ident, $f:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const u64,
            b: *const u64,
            n: *const u64,
            result: *mut u64,
        ) -> i32 {
            super::lambda_accel_init();
            let (a, b, n) = unsafe { (ld(a), ld(b), ld(n)) };
            unsafe { st(result, $f(&a, &b, &n)) };
            EOK
        }
    };
}

macro_rules! pair {
    ($name:ident, $q:expr, $r:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const u64,
            b: *const u64,
            quotient: *mut u64,
            remainder: *mut u64,
        ) -> i32 {
            super::lambda_accel_init();
            let (a, b) = unsafe { (ld(a), ld(b)) };
            let (q, r) = ($q(&a, &b), $r(&a, &b));
            unsafe {
                st(quotient, q);
                st(remainder, r);
            }
            EOK
        }
    };
}

binary!(zkvm_u256_le_add, |a, b| add(a, b).0);
binary!(zkvm_u256_le_sub, |a, b| sub(a, b).0);
binary!(zkvm_u256_le_mul, mul);
binary!(zkvm_u256_le_div, div);
binary!(zkvm_u256_le_mod, rem);
binary!(zkvm_u256_le_sdiv, sdiv);
binary!(zkvm_u256_le_smod, smod);
binary!(zkvm_u256_le_exp, exp);
modular!(zkvm_u256_le_addmod, addmod);
modular!(zkvm_u256_le_mulmod, mulmod);
pair!(zkvm_u256_le_divmod, div, rem);
pair!(zkvm_u256_le_sdivmod, sdiv, smod);

/// Test hook for selftest.c: operation `op` (0 add, 1 sub, 2 mul, 3 addmod,
/// 4 mulmod, 5 exp, 6 div, 7 mod, 9 sdiv, 10 smod) on the fallback path the
/// opcode functions take when a hook declines, which an honest run rarely
/// reaches. `EFAIL` for any other `op`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lambda_accel_u256_fallback(
    op: u32,
    a: *const u64,
    b: *const u64,
    m: *const u64,
    result: *mut u64,
) -> i32 {
    super::lambda_accel_init();
    let (a, b, m) = unsafe { (ld(a), ld(b), ld(m)) };
    let r = match op {
        0 => add(&a, &b).0,
        1 => sub(&a, &b).0,
        2 => mul(&a, &b),
        3 => soft_addmod(&a, &b, &m),
        4 => soft_mulmod(&a, &b, &m),
        5 => exp(&a, &b),
        6 => divrem(&a, &b).0,
        7 => divrem(&a, &b).1,
        9 => soft_sdiv(&a, &b),
        10 => soft_smod(&a, &b),
        _ => return super::EFAIL,
    };
    unsafe { st(result, r) };
    EOK
}
