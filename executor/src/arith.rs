//! The 256-bit modular arithmetic call: one operation on 256-bit values a call.
//!
//! ## The call
//!
//! `ECALL` with `a7` = [`ARITH256_SYSCALL_NUMBER`] (`−13`):
//! - `a0` (x10): the address of `X`, four little-endian `u64` words (the
//!   value's 64-bit limbs, least significant first: a `U256`'s own layout).
//!   The call replaces `X` by the result `D`.
//! - `a1` (x11): the address of `Y`, the same layout, read.
//! - `a2` (x12): the address of the modulus `M`, the same layout, read.
//! - `a3` (x13): the operation ([`ArithOp`]): 0 multiply, 1 add, 2 subtract.
//!
//! The result is `D = N mod M` for the operation's numerator `N`: `X·Y`,
//! `X + Y`, or `X + M − Y`. The table proves `N = Q·M + D` with `D < M` over
//! the integers, so `D` is the one residue whatever `X` and `Y` are.
//!
//! The call reads `Y` at the call's timestamp `T`, `M` at `T + 1`, and reads
//! `X` and writes `D` in one access at `T + 2`: any operand may alias any
//! other (`X = Y` squares).
//!
//! ## What the executor refuses
//!
//! A call the table cannot lay out stops the VM with [`ArithRefusal`]. Every
//! refusal is a completeness rule: the guest's wrapper checks its operands
//! first and never makes such a call, and none of them is what a proof's
//! soundness rests on.
//! - an operand address that is not 8-aligned, or whose 32 bytes cross a
//!   `2^32` boundary of its low address word;
//! - an operation other than 0, 1, 2;
//! - `M = 0` (no `D < M` exists);
//! - subtract with `Y > X + M` (the numerator is negative; no `Q ≥ 0`);
//! - multiply with a quotient of `2^272` or more (the table holds `Q` as 17
//!   16-bit limbs). This needs `X ≥ M` and `Y ≥ M`: with either below `M` the
//!   quotient is below the other operand. Add and subtract never reach it.
//!
//! ## The wide multiply-add call
//!
//! `ECALL` with `a7` = [`ARITH256_WIDE_SYSCALL_NUMBER`] (`−14`): `a0` → `C`
//! (replaced by `L`), `a1` → `E` (replaced by `H`), `a2` → `X`, `a3` → `Y`, all in
//! the same layout, with `X·Y + C + E = H·2^256 + L` (it never overflows:
//! `(2^256 − 1)^2 + 2·(2^256 − 1) = 2^512 − 1`). The ARITH256_WIDE table reads
//! `X` at `T`, `Y` at `T + 1`, and reads and replaces `C` and `E` at `T + 2`. It
//! refuses the address rule above and `C` overlapping `E` (two accesses of one
//! word at one timestamp); `X` and `Y` may alias anything.
//!
//! ## The divide call
//!
//! `ECALL` with `a7` = [`ARITH256_DIV_SYSCALL_NUMBER`] (`−15`): `a0` → `N_hi`
//! (replaced by the quotient `Q`), `a1` → `N_lo` (replaced by the remainder
//! `D`), `a2` → `M`, with `N_hi·2^256 + N_lo = Q·M + D`, `D < M`. It refuses the
//! address rule, `M = 0`, `N_hi ≥ M` (then `Q ≥ 2^256`), and `N_hi` overlapping
//! `N_lo`; `M` may alias either. The ARITH256_DIV table reads `M` at `T + 1`
//! and reads and replaces `N_hi` and `N_lo` at `T + 2`.

// Limb arithmetic reads several arrays at one position: loops over the
// position say so most plainly.
#![allow(clippy::needless_range_loop)]

use crate::vm::memory::GuestMemory;

/// The call's number in `a7`: `−13` as a 64-bit two's complement.
pub const ARITH256_SYSCALL_NUMBER: u64 = u64::MAX - 12;

/// A 256-bit value as four little-endian 64-bit limbs.
pub type U256 = [u64; 4];

/// Bytes of one operand in memory.
pub const OPERAND_BYTES: u64 = 32;

/// 16-bit limbs of the quotient the table holds: `Q < 2^272`.
pub const QUOTIENT_LIMBS: usize = 17;

/// The operation in `a3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ArithOp {
    /// `D = X·Y mod M`.
    Mul = 0,
    /// `D = (X + Y) mod M`.
    Add = 1,
    /// `D = (X − Y) mod M`, as `(X + M − Y) mod M`.
    Sub = 2,
}

impl ArithOp {
    pub const ALL: [ArithOp; 3] = [ArithOp::Mul, ArithOp::Add, ArithOp::Sub];

    /// The operation a register value names, if any.
    pub fn from_register(value: u64) -> Option<Self> {
        match value {
            0 => Some(Self::Mul),
            1 => Some(Self::Add),
            2 => Some(Self::Sub),
            _ => None,
        }
    }
}

/// Why the executor refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ArithRefusal {
    #[error("ARITH256: operation {0} is none of 0 (multiply), 1 (add), 2 (subtract)")]
    UnknownOp(u64),
    #[error("ARITH256: the operand at {0:#x} is not 8-aligned")]
    Misaligned(u64),
    #[error("ARITH256: the operand at {0:#x} crosses a 2^32 boundary of its low address word")]
    CrossesBoundary(u64),
    #[error("ARITH256: the modulus is zero")]
    ZeroModulus,
    #[error("ARITH256: subtract with Y > X + M")]
    NegativeDifference,
    #[error("ARITH256: multiply with a quotient of 2^272 or more; reduce X or Y below M first")]
    QuotientTooLarge,
    #[error("ARITH256: the doubleword access at {0:#x} failed")]
    Memory(u64),
    #[error("ARITH256_WIDE: the outputs at {0:#x} and {1:#x} overlap")]
    OutputsOverlap(u64, u64),
}

/// One call's answer: the result `D < M` and the quotient `Q` the table
/// holds, `N = Q·M + D`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arith256 {
    pub d: U256,
    /// `Q` as five little-endian 64-bit limbs; below `2^272`, so the fifth is
    /// below `2^16`.
    pub q: [u64; 5],
}

/// `D` and `Q` of `op` on `x`, `y`, `m`, or why the table cannot hold them.
pub fn arith256(op: ArithOp, x: &U256, y: &U256, m: &U256) -> Result<Arith256, ArithRefusal> {
    if is_zero(m) {
        return Err(ArithRefusal::ZeroModulus);
    }
    let numerator = numerator(op, x, y, m)?;
    let (q, d) = div_rem(&numerator, m);
    if q[5..].iter().any(|&l| l != 0) || q[4] >> 16 != 0 {
        return Err(ArithRefusal::QuotientTooLarge);
    }
    Ok(Arith256 {
        d,
        q: [q[0], q[1], q[2], q[3], q[4]],
    })
}

/// The operation's numerator `N` as eight little-endian limbs: `X·Y`,
/// `X + Y`, or `X + M − Y` (refused when negative).
pub fn numerator(op: ArithOp, x: &U256, y: &U256, m: &U256) -> Result<[u64; 8], ArithRefusal> {
    match op {
        ArithOp::Mul => Ok(mul_wide(x, y)),
        ArithOp::Add => {
            let (s, c) = add(x, y);
            Ok([s[0], s[1], s[2], s[3], u64::from(c), 0, 0, 0])
        }
        ArithOp::Sub => {
            let (s, c) = add(x, m);
            let wide = [s[0], s[1], s[2], s[3], u64::from(c)];
            let (diff, borrow) = sub_n(&wide, &[y[0], y[1], y[2], y[3], 0]);
            if borrow {
                return Err(ArithRefusal::NegativeDifference);
            }
            Ok([diff[0], diff[1], diff[2], diff[3], diff[4], 0, 0, 0])
        }
    }
}

/// The address rule: each operand 8-aligned, its 32 bytes below one `2^32`
/// boundary of its low address word.
pub fn operands_ok(addresses: [u64; 3]) -> Result<(), ArithRefusal> {
    const TOP: u64 = 1 << 32;
    for a in addresses {
        if !a.is_multiple_of(8) {
            return Err(ArithRefusal::Misaligned(a));
        }
        if (a % TOP) + (OPERAND_BYTES - 1) >= TOP {
            return Err(ArithRefusal::CrossesBoundary(a));
        }
    }
    Ok(())
}

/// The call on guest memory: the operands at `x_addr`, `y_addr`, `m_addr`
/// and the operation register `op`, `D` written over `X`. Returns the call's
/// operands and answer (what the table's row holds).
pub fn run_call<M: GuestMemory>(
    memory: &mut M,
    x_addr: u64,
    y_addr: u64,
    m_addr: u64,
    op: u64,
) -> Result<ArithCall, ArithRefusal> {
    operands_ok([x_addr, y_addr, m_addr])?;
    let op = ArithOp::from_register(op).ok_or(ArithRefusal::UnknownOp(op))?;
    let load = |memory: &M, addr: u64| -> Result<U256, ArithRefusal> {
        let mut v = [0u64; 4];
        for (i, limb) in v.iter_mut().enumerate() {
            let at = addr + 8 * i as u64;
            *limb = memory
                .load_doubleword(at)
                .map_err(|_| ArithRefusal::Memory(at))?;
        }
        Ok(v)
    };
    let y = load(memory, y_addr)?;
    let m = load(memory, m_addr)?;
    let x = load(memory, x_addr)?;
    let answer = arith256(op, &x, &y, &m)?;
    for (i, &limb) in answer.d.iter().enumerate() {
        let at = x_addr + 8 * i as u64;
        memory
            .store_doubleword(at, limb)
            .map_err(|_| ArithRefusal::Memory(at))?;
    }
    Ok(ArithCall {
        op,
        x,
        y,
        m,
        answer,
    })
}

/// One call's operands (as read) and answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArithCall {
    pub op: ArithOp,
    pub x: U256,
    pub y: U256,
    pub m: U256,
    pub answer: Arith256,
}

// ---- the wide multiply-add ----

/// The wide multiply-add call's number in `a7`: `−14` as a 64-bit two's
/// complement.
pub const ARITH256_WIDE_SYSCALL_NUMBER: u64 = u64::MAX - 13;

/// `X·Y + C + E` as its low and its high 256 bits, `(L, H)`.
pub fn muladd256(x: &U256, y: &U256, c: &U256, e: &U256) -> (U256, U256) {
    let mut n = mul_wide(x, y);
    for addend in [c, e] {
        let mut carry = false;
        for i in 0..8 {
            let a = if i < 4 { addend[i] } else { 0 };
            let (s1, c1) = n[i].overflowing_add(a);
            let (s2, c2) = s1.overflowing_add(u64::from(carry));
            n[i] = s2;
            carry = c1 || c2;
        }
        debug_assert!(!carry, "X·Y + C + E < 2^512");
    }
    ([n[0], n[1], n[2], n[3]], [n[4], n[5], n[6], n[7]])
}

/// One wide call's operands (as read) and its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideCall {
    pub x: U256,
    pub y: U256,
    pub c: U256,
    pub e: U256,
    pub lo: U256,
    pub hi: U256,
}

/// The wide call on guest memory: `C` at `c_addr` replaced by `L`, `E` at
/// `e_addr` by `H`, `X` and `Y` read.
pub fn run_wide_call<M: GuestMemory>(
    memory: &mut M,
    c_addr: u64,
    e_addr: u64,
    x_addr: u64,
    y_addr: u64,
) -> Result<WideCall, ArithRefusal> {
    operands_ok([c_addr, e_addr, x_addr])?;
    operands_ok([y_addr, y_addr, y_addr])?;
    if c_addr.abs_diff(e_addr) < OPERAND_BYTES {
        return Err(ArithRefusal::OutputsOverlap(c_addr, e_addr));
    }
    let load = |memory: &M, addr: u64| -> Result<U256, ArithRefusal> {
        let mut v = [0u64; 4];
        for (i, limb) in v.iter_mut().enumerate() {
            let at = addr + 8 * i as u64;
            *limb = memory
                .load_doubleword(at)
                .map_err(|_| ArithRefusal::Memory(at))?;
        }
        Ok(v)
    };
    let x = load(memory, x_addr)?;
    let y = load(memory, y_addr)?;
    let c = load(memory, c_addr)?;
    let e = load(memory, e_addr)?;
    let (lo, hi) = muladd256(&x, &y, &c, &e);
    for (addr, v) in [(c_addr, &lo), (e_addr, &hi)] {
        for (i, &limb) in v.iter().enumerate() {
            let at = addr + 8 * i as u64;
            memory
                .store_doubleword(at, limb)
                .map_err(|_| ArithRefusal::Memory(at))?;
        }
    }
    Ok(WideCall { x, y, c, e, lo, hi })
}

// ---- the divide ----

/// The divide call's number in `a7`: `−15` as a 64-bit two's complement.
pub const ARITH256_DIV_SYSCALL_NUMBER: u64 = u64::MAX - 14;

/// The arithmetic ECALL and its operand access schedule, shared by the
/// executor's history and the prover's replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithmeticCall {
    Modular,
    Wide,
    Divide,
}

impl ArithmeticCall {
    pub fn from_syscall(number: u64) -> Option<Self> {
        match number {
            ARITH256_SYSCALL_NUMBER => Some(Self::Modular),
            ARITH256_WIDE_SYSCALL_NUMBER => Some(Self::Wide),
            ARITH256_DIV_SYSCALL_NUMBER => Some(Self::Divide),
            _ => None,
        }
    }

    /// Register indices paired with their offsets from the ECALL timestamp.
    pub fn register_reads(self) -> &'static [(u8, u64)] {
        match self {
            Self::Modular => &[(11, 0), (12, 1), (10, 2), (13, 1)],
            Self::Wide => &[(12, 0), (13, 1), (10, 2), (11, 2)],
            Self::Divide => &[(12, 1), (10, 2), (11, 2)],
        }
    }

    /// The pointer registers, in word access order.
    pub fn word_operands(self) -> &'static [(u8, u64)] {
        let reads = self.register_reads();
        match self {
            Self::Modular => &reads[..3],
            Self::Wide | Self::Divide => reads,
        }
    }
}

/// `(Q, D)` of `(hi·2^256 + lo) / m`, or why the table cannot hold them.
pub fn div512(hi: &U256, lo: &U256, m: &U256) -> Result<(U256, U256), ArithRefusal> {
    if is_zero(m) {
        return Err(ArithRefusal::ZeroModulus);
    }
    let n = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
    let (q, d) = div_rem(&n, m);
    if q[4..].iter().any(|&l| l != 0) {
        return Err(ArithRefusal::QuotientTooLarge);
    }
    Ok(([q[0], q[1], q[2], q[3]], d))
}

/// One divide call's operands (as read) and its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DivCall {
    pub hi: U256,
    pub lo: U256,
    pub m: U256,
    pub q: U256,
    pub d: U256,
}

/// The divide call on guest memory: `N_hi` at `hi_addr` replaced by `Q`,
/// `N_lo` at `lo_addr` by `D`, `M` read.
pub fn run_div_call<M: GuestMemory>(
    memory: &mut M,
    hi_addr: u64,
    lo_addr: u64,
    m_addr: u64,
) -> Result<DivCall, ArithRefusal> {
    operands_ok([hi_addr, lo_addr, m_addr])?;
    if hi_addr.abs_diff(lo_addr) < OPERAND_BYTES {
        return Err(ArithRefusal::OutputsOverlap(hi_addr, lo_addr));
    }
    let load = |memory: &M, addr: u64| -> Result<U256, ArithRefusal> {
        let mut v = [0u64; 4];
        for (i, limb) in v.iter_mut().enumerate() {
            let at = addr + 8 * i as u64;
            *limb = memory
                .load_doubleword(at)
                .map_err(|_| ArithRefusal::Memory(at))?;
        }
        Ok(v)
    };
    let m = load(memory, m_addr)?;
    let hi = load(memory, hi_addr)?;
    let lo = load(memory, lo_addr)?;
    let (q, d) = div512(&hi, &lo, &m)?;
    for (addr, v) in [(hi_addr, &q), (lo_addr, &d)] {
        for (i, &limb) in v.iter().enumerate() {
            let at = addr + 8 * i as u64;
            memory
                .store_doubleword(at, limb)
                .map_err(|_| ArithRefusal::Memory(at))?;
        }
    }
    Ok(DivCall { hi, lo, m, q, d })
}

// ---- limb arithmetic ----

fn is_zero(v: &[u64]) -> bool {
    v.iter().all(|&l| l == 0)
}

/// `a + b` and the carry out.
fn add(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut carry = false;
    for i in 0..4 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(u64::from(carry));
        out[i] = s;
        carry = c1 || c2;
    }
    (out, carry)
}

/// `a − b` over `N` limbs and the borrow out.
fn sub_n<const N: usize>(a: &[u64; N], b: &[u64; N]) -> ([u64; N], bool) {
    let mut out = [0u64; N];
    let mut borrow = false;
    for i in 0..N {
        let (s, b1) = a[i].overflowing_sub(b[i]);
        let (s, b2) = s.overflowing_sub(u64::from(borrow));
        out[i] = s;
        borrow = b1 || b2;
    }
    (out, borrow)
}

/// The 512-bit product `a·b`.
pub fn mul_wide(a: &U256, b: &U256) -> [u64; 8] {
    let mut out = [0u64; 8];
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let t = u128::from(a[i]) * u128::from(b[j]) + u128::from(out[i + j]) + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + 4] = carry as u64;
    }
    out
}

/// `(u / v, u mod v)` for a nonzero `v`: Knuth's algorithm D on 64-bit
/// limbs (the quotient's limbs from the top, each estimated from the top two
/// limbs of the running remainder and corrected at most twice).
pub fn div_rem(u: &[u64; 8], v: &U256) -> ([u64; 8], U256) {
    let n = v.iter().rposition(|&l| l != 0).expect("a nonzero divisor") + 1;
    let mut q = [0u64; 8];
    if n == 1 {
        let d = u128::from(v[0]);
        let mut rem: u128 = 0;
        for i in (0..8).rev() {
            let cur = (rem << 64) | u128::from(u[i]);
            q[i] = (cur / d) as u64;
            rem = cur % d;
        }
        return (q, [rem as u64, 0, 0, 0]);
    }
    let Some(top) = u.iter().rposition(|&l| l != 0) else {
        return (q, [0; 4]);
    };
    let m = top + 1;
    if m < n {
        return (q, [u[0], u[1], u[2], u[3]]);
    }
    // Normalise: the divisor's top limb gets its top bit set.
    let s = v[n - 1].leading_zeros();
    let shl = |x: u64, lower: u64| {
        if s == 0 {
            x
        } else {
            (x << s) | (lower >> (64 - s))
        }
    };
    let mut vn = [0u64; 4];
    for i in (1..n).rev() {
        vn[i] = shl(v[i], v[i - 1]);
    }
    vn[0] = v[0] << s;
    let mut un = [0u64; 9];
    un[m] = if s == 0 { 0 } else { u[m - 1] >> (64 - s) };
    for i in (1..m).rev() {
        un[i] = shl(u[i], u[i - 1]);
    }
    un[0] = u[0] << s;

    const B: u128 = 1 << 64;
    let (v1, v2) = (u128::from(vn[n - 1]), u128::from(vn[n - 2]));
    for j in (0..=m - n).rev() {
        let num = (u128::from(un[j + n]) << 64) | u128::from(un[j + n - 1]);
        let mut qhat = num / v1;
        let mut rhat = num % v1;
        while qhat >= B || qhat * v2 > ((rhat << 64) | u128::from(un[j + n - 2])) {
            qhat -= 1;
            rhat += v1;
            if rhat >= B {
                break;
            }
        }
        // un[j..=j+n] −= qhat·vn.
        let mut borrow: i128 = 0;
        let mut carry: u128 = 0;
        for i in 0..n {
            let p = qhat * u128::from(vn[i]) + carry;
            carry = p >> 64;
            let t = i128::from(un[i + j]) - i128::from(p as u64) - borrow;
            un[i + j] = t as u64;
            borrow = i128::from(t < 0);
        }
        let t = i128::from(un[j + n]) - carry as i128 - borrow;
        un[j + n] = t as u64;
        q[j] = qhat as u64;
        if t < 0 {
            // qhat was one too large: add the divisor back.
            q[j] = q[j].wrapping_sub(1);
            let mut c: u128 = 0;
            for i in 0..n {
                let t = u128::from(un[i + j]) + u128::from(vn[i]) + c;
                un[i + j] = t as u64;
                c = t >> 64;
            }
            un[j + n] = un[j + n].wrapping_add(c as u64);
        }
    }
    let mut r = [0u64; 4];
    for i in 0..n {
        r[i] = if s == 0 {
            un[i]
        } else {
            (un[i] >> s) | (un[i + 1] << (64 - s))
        };
    }
    (q, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `u / v` one bit at a time: the reference [`div_rem`] is checked against.
    fn slow_div_rem(u: &[u64; 8], v: &U256) -> ([u64; 8], U256) {
        let mut q = [0u64; 8];
        let mut r = [0u64; 5];
        for bit in (0..512).rev() {
            // r = 2r + bit
            let mut carry = (u[bit / 64] >> (bit % 64)) & 1;
            for limb in r.iter_mut() {
                let next = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next;
            }
            let wide = [v[0], v[1], v[2], v[3], 0];
            let (diff, borrow) = sub_n(&r, &wide);
            if !borrow {
                r = diff;
                q[bit / 64] |= 1 << (bit % 64);
            }
        }
        (q, [r[0], r[1], r[2], r[3]])
    }

    /// A deterministic stream of limbs, with runs of zeros and of ones.
    fn limbs(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        match *seed % 8 {
            0 => 0,
            1 => u64::MAX,
            2 => 1,
            3 => 1 << (*seed % 64),
            _ => *seed,
        }
    }

    fn value(seed: &mut u64, top: usize) -> U256 {
        std::array::from_fn(|i| if i < top { limbs(seed) } else { 0 })
    }

    #[test]
    fn div_rem_is_long_division() {
        let mut seed = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..20_000 {
            let un: [u64; 8] = std::array::from_fn(|_| limbs(&mut seed));
            let top = 1 + (seed % 4) as usize;
            let mut v = value(&mut seed, top);
            if is_zero(&v) {
                v[0] = 1;
            }
            assert_eq!(div_rem(&un, &v), slow_div_rem(&un, &v), "{un:x?} / {v:x?}");
        }
    }

    #[test]
    fn mul_wide_is_the_product() {
        let mut seed = 7;
        for _ in 0..2_000 {
            let (a, b) = (value(&mut seed, 4), value(&mut seed, 4));
            let p = mul_wide(&a, &b);
            // p / b = a, remainder 0, when b ≠ 0.
            if !is_zero(&b) {
                let (q, r) = slow_div_rem(&p, &b);
                assert_eq!(&q[..4], &a[..]);
                assert!(q[4..].iter().all(|&l| l == 0));
                assert_eq!(r, [0; 4]);
            }
        }
    }

    /// Every answer satisfies `N = Q·M + D`, `D < M`, and the refusals are
    /// exactly the cases the table cannot hold.
    #[test]
    fn answers_and_refusals() {
        let mut seed = 99;
        for _ in 0..5_000 {
            let tops = (seed % 4) as usize + 1;
            let (x, y) = (value(&mut seed, 4), value(&mut seed, 4));
            let m = value(&mut seed, tops);
            for op in ArithOp::ALL {
                let got = arith256(op, &x, &y, &m);
                if is_zero(&m) {
                    assert_eq!(got, Err(ArithRefusal::ZeroModulus));
                    continue;
                }
                match numerator(op, &x, &y, &m) {
                    Err(e) => {
                        assert_eq!(e, ArithRefusal::NegativeDifference);
                        assert_eq!(op, ArithOp::Sub);
                        assert_eq!(got, Err(e));
                    }
                    Ok(n) => {
                        let (q, d) = slow_div_rem(&n, &m);
                        let fits = q[5..].iter().all(|&l| l == 0) && q[4] < 1 << 16;
                        if fits {
                            let a = got.expect("held");
                            assert_eq!(a.d, d);
                            assert_eq!(&a.q[..], &q[..5]);
                        } else {
                            assert_eq!(op, ArithOp::Mul);
                            assert_eq!(got, Err(ArithRefusal::QuotientTooLarge));
                        }
                    }
                }
            }
        }
    }

    /// A multiply with either operand below the modulus is never refused.
    #[test]
    fn one_reduced_operand_suffices() {
        let mut seed = 5;
        for _ in 0..5_000 {
            let top = (seed % 4) as usize + 1;
            let m = value(&mut seed, top);
            if is_zero(&m) {
                continue;
            }
            let big = value(&mut seed, 4);
            let small = div_rem(&[big[0], big[1], big[2], big[3], 0, 0, 0, 0], &m).1;
            assert!(arith256(ArithOp::Mul, &big, &small, &m).is_ok());
            assert!(arith256(ArithOp::Mul, &small, &big, &m).is_ok());
            assert!(arith256(ArithOp::Add, &big, &big, &m).is_ok());
            assert!(arith256(ArithOp::Sub, &big, &small, &m).is_ok());
        }
    }

    #[test]
    fn the_address_rule() {
        assert_eq!(operands_ok([0, 8, 0x1000]), Ok(()));
        assert_eq!(operands_ok([4, 8, 16]), Err(ArithRefusal::Misaligned(4)));
        let last = (1u64 << 32) - 32;
        assert_eq!(operands_ok([last, last, last]), Ok(()));
        assert_eq!(
            operands_ok([8, last + 8, 16]),
            Err(ArithRefusal::CrossesBoundary(last + 8))
        );
        assert_eq!(
            operands_ok([8, 16, (5u64 << 32) + last + 8]),
            Err(ArithRefusal::CrossesBoundary((5u64 << 32) + last + 8))
        );
    }

    #[test]
    fn the_operation_register() {
        assert_eq!(ArithOp::from_register(0), Some(ArithOp::Mul));
        assert_eq!(ArithOp::from_register(1), Some(ArithOp::Add));
        assert_eq!(ArithOp::from_register(2), Some(ArithOp::Sub));
        assert_eq!(ArithOp::from_register(3), None);
        assert_eq!(ArithOp::from_register(u64::MAX), None);
        for op in ArithOp::ALL {
            assert_eq!(ArithOp::from_register(op as u64), Some(op));
        }
    }

    /// `muladd256` is the integer `X·Y + C + E` split at `2^256`: its high half
    /// is that value's quotient by `2^256` (long division), its low half the
    /// remainder; at all ones it is `2^512 − 1`.
    #[test]
    fn muladd256_splits_the_sum() {
        let mut seed = 31;
        for _ in 0..5_000 {
            let (x, y, c, e) = (
                value(&mut seed, 4),
                value(&mut seed, 4),
                value(&mut seed, 4),
                value(&mut seed, 4),
            );
            let (lo, hi) = muladd256(&x, &y, &c, &e);
            // (H·2^256 + L − C − E) / Y = X when Y ≠ 0.
            let mut n = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
            for addend in [c, e] {
                let (d, borrow) = sub_n(
                    &n,
                    &[addend[0], addend[1], addend[2], addend[3], 0, 0, 0, 0],
                );
                assert!(!borrow);
                n = d;
            }
            if !is_zero(&y) {
                let (q, r) = slow_div_rem(&n, &y);
                assert_eq!(&q[..4], &x[..]);
                assert!(q[4..].iter().all(|&l| l == 0));
                assert_eq!(r, [0; 4]);
            } else {
                assert!(is_zero(&n));
            }
        }
        let max = [u64::MAX; 4];
        assert_eq!(muladd256(&max, &max, &max, &max), (max, max));
    }

    fn store(memory: &mut crate::vm::memory::Memory, addr: u64, v: &U256) {
        for (i, &l) in v.iter().enumerate() {
            memory.store_doubleword(addr + 8 * i as u64, l).unwrap();
        }
    }

    fn load(memory: &crate::vm::memory::Memory, addr: u64) -> U256 {
        std::array::from_fn(|i| memory.load_doubleword(addr + 8 * i as u64).unwrap())
    }

    /// The calls on guest memory: the result written over `X` (and `C`, `E`),
    /// the operands read before any write, aliasing allowed where the table
    /// allows it, and the refusals before anything is written.
    #[test]
    fn the_calls_on_memory() {
        use crate::vm::memory::Memory;
        assert_eq!(ARITH256_SYSCALL_NUMBER, (-13i64) as u64);
        assert_eq!(ARITH256_WIDE_SYSCALL_NUMBER, (-14i64) as u64);
        let (x, y, m) = ([5, 6, 7, 8], [1, 2, 3, 4], [9, 9, 9, 9]);
        let mut memory = Memory::default();
        store(&mut memory, 0x100, &x);
        store(&mut memory, 0x200, &y);
        store(&mut memory, 0x300, &m);
        let call = run_call(&mut memory, 0x100, 0x200, 0x300, 0).unwrap();
        assert_eq!(call.answer, arith256(ArithOp::Mul, &x, &y, &m).unwrap());
        assert_eq!(load(&memory, 0x100), call.answer.d);
        assert_eq!(load(&memory, 0x200), y);
        // A square: X and Y at one address.
        store(&mut memory, 0x100, &x);
        let sq = run_call(&mut memory, 0x100, 0x100, 0x300, 0).unwrap();
        assert_eq!(sq.answer, arith256(ArithOp::Mul, &x, &x, &m).unwrap());
        // Refusals leave memory as it was.
        store(&mut memory, 0x100, &x);
        assert_eq!(
            run_call(&mut memory, 0x100, 0x200, 0x300, 3),
            Err(ArithRefusal::UnknownOp(3))
        );
        assert_eq!(
            run_call(&mut memory, 0x104, 0x200, 0x300, 0),
            Err(ArithRefusal::Misaligned(0x104))
        );
        store(&mut memory, 0x400, &[0; 4]);
        assert_eq!(
            run_call(&mut memory, 0x100, 0x200, 0x400, 1),
            Err(ArithRefusal::ZeroModulus)
        );
        assert_eq!(load(&memory, 0x100), x);

        let (c, e) = ([11, 12, 13, 14], [21, 22, 23, 24]);
        store(&mut memory, 0x500, &c);
        store(&mut memory, 0x600, &e);
        let wide = run_wide_call(&mut memory, 0x500, 0x600, 0x100, 0x200).unwrap();
        let (lo, hi) = muladd256(&x, &y, &c, &e);
        assert_eq!((wide.lo, wide.hi), (lo, hi));
        assert_eq!((load(&memory, 0x500), load(&memory, 0x600)), (lo, hi));
        // X aliasing C: read before C is replaced.
        store(&mut memory, 0x500, &c);
        let aliased = run_wide_call(&mut memory, 0x500, 0x600, 0x500, 0x200).unwrap();
        assert_eq!((aliased.lo, aliased.hi), muladd256(&c, &y, &c, &hi));
        // Overlapping outputs are refused, nothing written.
        store(&mut memory, 0x500, &c);
        assert_eq!(
            run_wide_call(&mut memory, 0x500, 0x518, 0x100, 0x200),
            Err(ArithRefusal::OutputsOverlap(0x500, 0x518))
        );
        assert_eq!(load(&memory, 0x500), c);
        assert!(run_wide_call(&mut memory, 0x500, 0x520, 0x100, 0x200).is_ok());
    }

    /// `div512` is long division of the 512-bit `hi·2^256 + lo`, refused
    /// exactly when the quotient needs more than 256 bits or `m = 0`; on
    /// memory it writes `Q` over `N_hi` and `D` over `N_lo`.
    #[test]
    fn div512_is_long_division() {
        use crate::vm::memory::Memory;
        let mut seed = 77;
        for _ in 0..5_000 {
            let top = (seed % 4) as usize + 1;
            let m = value(&mut seed, top);
            let (hi, lo) = (value(&mut seed, 4), value(&mut seed, 4));
            let got = div512(&hi, &lo, &m);
            if is_zero(&m) {
                assert_eq!(got, Err(ArithRefusal::ZeroModulus));
                continue;
            }
            let n = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
            let (q, d) = slow_div_rem(&n, &m);
            if q[4..].iter().any(|&l| l != 0) {
                assert_eq!(got, Err(ArithRefusal::QuotientTooLarge));
            } else {
                assert_eq!(got, Ok(([q[0], q[1], q[2], q[3]], d)));
            }
        }
        let mut memory = Memory::default();
        let (hi, lo, m) = ([1, 0, 0, 0], [5, 6, 7, 8], [9, 9, 9, 9]);
        store(&mut memory, 0x100, &hi);
        store(&mut memory, 0x200, &lo);
        store(&mut memory, 0x300, &m);
        let call = run_div_call(&mut memory, 0x100, 0x200, 0x300).unwrap();
        let (q, d) = div512(&hi, &lo, &m).unwrap();
        assert_eq!((call.q, call.d), (q, d));
        assert_eq!((load(&memory, 0x100), load(&memory, 0x200)), (q, d));
        assert_eq!(
            run_div_call(&mut memory, 0x100, 0x110, 0x300),
            Err(ArithRefusal::OutputsOverlap(0x100, 0x110))
        );
        store(&mut memory, 0x100, &m);
        assert_eq!(
            run_div_call(&mut memory, 0x100, 0x200, 0x300),
            Err(ArithRefusal::QuotientTooLarge)
        );
        assert_eq!(ARITH256_DIV_SYSCALL_NUMBER, (-15i64) as u64);
    }

    #[test]
    fn edge_moduli() {
        let max = [u64::MAX; 4];
        let one = [1, 0, 0, 0];
        // M = 1: every result is 0.
        for op in ArithOp::ALL {
            let a = arith256(op, &[5, 0, 0, 0], &[3, 0, 0, 0], &one).unwrap();
            assert_eq!(a.d, [0; 4]);
        }
        // M = 2^256 − 1, X = Y = M − 1: (M − 1)^2 mod M = 1.
        let mm1 = [u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX];
        assert_eq!(arith256(ArithOp::Mul, &mm1, &mm1, &max).unwrap().d, one);
        // (M − 1) + (M − 1) mod M = M − 2.
        let mm2 = [u64::MAX - 2, u64::MAX, u64::MAX, u64::MAX];
        assert_eq!(arith256(ArithOp::Add, &mm1, &mm1, &max).unwrap().d, mm2);
        // 0 − 1 mod M = M − 1.
        assert_eq!(arith256(ArithOp::Sub, &[0; 4], &one, &max).unwrap().d, mm1);
        // Unreduced X = 2^256 − 1 with M = 1 and Y = 0: subtract reaches Q = 2^256.
        let a = arith256(ArithOp::Sub, &max, &[0; 4], &one).unwrap();
        assert_eq!(a.q, [0, 0, 0, 0, 1]);
        // Both operands unreduced and M = 1: Q = (2^256 − 1)^2, refused.
        assert_eq!(
            arith256(ArithOp::Mul, &max, &max, &one),
            Err(ArithRefusal::QuotientTooLarge)
        );
    }
}
