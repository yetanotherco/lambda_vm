//! The C++ guest's crypto library on the ethrex guest's provider
//! (`lambda-vm-ethrex-crypto`): the EF zkVM accelerator functions
//! (`zkvm_accelerators.h`) the guest has no direct LambdaVM call for, and the U256
//! opcode hooks, with C linkage.
//!
//! - MODEXP: the arithmetic calls.
//! - BN254 G1 add, G1 mul and the pairing check: the BN254 field calls.
//! - The EIP-2537 BLS12-381 operations and KZG point evaluation: the BLS12-381
//!   field calls.
//! - P-256 verification: the arithmetic calls.
//! - ADDMOD, MULMOD, DIV, MOD, SDIV, SMOD on little-endian limbs: one arithmetic
//!   call each where the provider takes the operands (`false`: the caller computes
//!   the result itself).
//!
//! The provider rejects what the execution specs reject (non-canonical field
//! elements, points off the curve or outside the subgroup where required); such
//! an input is `ZKVM_EFAIL` here, which the guest's wrappers turn into the
//! precompile's failure. The C++ runtime owns the heap: Rust allocates through its
//! `malloc` (`CAlloc`).

use core::alloc::{GlobalAlloc, Layout};
use core::slice;

use ethrex_crypto::Crypto as Provider;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;

// Keep the `sys_*` symbols std's zkvm platform layer links against.
use lambda_vm_syscalls as _;

const P: LambdaVmEcsmCrypto = LambdaVmEcsmCrypto;

const EOK: i32 = 0;
const EFAIL: i32 = -1;

// ---- heap: the C++ runtime's ------------------------------------------------------

unsafe extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn aligned_alloc(alignment: usize, size: usize) -> *mut u8;
}

/// The C++ runtime's bump allocator (16-byte aligned, never frees).
struct CAlloc;

unsafe impl GlobalAlloc for CAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe {
            if layout.align() <= 16 {
                malloc(layout.size())
            } else {
                aligned_alloc(layout.align(), layout.size())
            }
        }
    }

    unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
}

#[global_allocator]
static ALLOC: CAlloc = CAlloc;

// ---- helpers ---------------------------------------------------------------------

unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

unsafe fn array<'a, const N: usize>(ptr: *const u8) -> &'a [u8; N] {
    unsafe { &*(ptr as *const [u8; N]) }
}

unsafe fn put<const N: usize>(out: *mut u8, value: &[u8; N]) {
    unsafe { core::ptr::copy_nonoverlapping(value.as_ptr(), out, N) }
}

fn split48<const N: usize>(bytes: &[u8]) -> [[u8; 48]; N] {
    core::array::from_fn(|i| bytes[48 * i..48 * (i + 1)].try_into().unwrap())
}

/// An EF G1 point (96 bytes: x, y) as the provider's `(x, y)`.
unsafe fn g1(ptr: *const u8) -> ([u8; 48], [u8; 48]) {
    let [x, y] = split48::<2>(unsafe { array::<96>(ptr) });
    (x, y)
}

/// An EF G2 point (192 bytes: x.c0, x.c1, y.c0, y.c1) as the provider's tuple.
#[allow(clippy::type_complexity)]
unsafe fn g2(ptr: *const u8) -> ([u8; 48], [u8; 48], [u8; 48], [u8; 48]) {
    let [a, b, c, d] = split48::<4>(unsafe { array::<192>(ptr) });
    (a, b, c, d)
}

fn status<T>(result: Result<T, impl Sized>, out: impl FnOnce(T)) -> i32 {
    match result {
        Ok(value) => {
            out(value);
            EOK
        }
        Err(_) => EFAIL,
    }
}

// ---- MODEXP ------------------------------------------------------------------------

/// `output` gets `mod_len` bytes: base^exp mod modulus, big-endian, or zeros for a
/// zero modulus.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_modexp(
    base: *const u8,
    base_len: usize,
    exp: *const u8,
    exp_len: usize,
    modulus: *const u8,
    mod_len: usize,
    output: *mut u8,
) -> i32 {
    let (base, exp, modulus) = unsafe {
        (
            bytes(base, base_len),
            bytes(exp, exp_len),
            bytes(modulus, mod_len),
        )
    };
    let out = unsafe { slice::from_raw_parts_mut(output, mod_len) };
    out.fill(0);
    if modulus.iter().all(|byte| *byte == 0) {
        return EOK;
    }
    let Ok(result) = P.modexp(base, exp, modulus) else {
        return EFAIL;
    };
    // Below the modulus: right-aligned in its width, leading zero bytes dropped.
    let significant = &result[result.iter().take_while(|byte| **byte == 0).count()..];
    if significant.len() > out.len() {
        return EFAIL;
    }
    let start = out.len() - significant.len();
    out[start..].copy_from_slice(significant);
    EOK
}

// ---- BN254 -------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bn254_g1_add(p1: *const u8, p2: *const u8, result: *mut u8) -> i32 {
    let (a, b) = unsafe { (array::<64>(p1), array::<64>(p2)) };
    status(P.bn254_g1_add(a, b), |r| unsafe { put(result, &r) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bn254_g1_mul(
    point: *const u8,
    scalar: *const u8,
    result: *mut u8,
) -> i32 {
    let (p, k) = unsafe { (array::<64>(point), array::<32>(scalar)) };
    status(P.bn254_g1_mul(p, k), |r| unsafe { put(result, &r) })
}

/// `pairs`: `num_pairs` entries of G1 (64 bytes) and G2 (128 bytes, EVM order).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bn254_pairing(
    pairs: *const u8,
    num_pairs: usize,
    verified: *mut bool,
) -> i32 {
    let all = unsafe { bytes(pairs, num_pairs * 192) };
    let pairs: Vec<(&[u8], &[u8])> = all
        .chunks_exact(192)
        .map(|pair| pair.split_at(64))
        .collect();
    status(P.bn254_pairing_check(&pairs), |ok| unsafe {
        *verified = ok
    })
}

// ---- BLS12-381 (EIP-2537) and KZG ---------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g1_add(p1: *const u8, p2: *const u8, result: *mut u8) -> i32 {
    let (a, b) = unsafe { (g1(p1), g1(p2)) };
    status(P.bls12_381_g1_add(a, b), |r| unsafe { put(result, &r) })
}

/// `pairs`: `num_pairs` entries of a G1 point (96 bytes) and a scalar (32 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g1_msm(
    pairs: *const u8,
    num_pairs: usize,
    result: *mut u8,
) -> i32 {
    let all = unsafe { bytes(pairs, num_pairs * 128) };
    let pairs: Vec<_> = all
        .chunks_exact(128)
        .map(|e| (unsafe { g1(e.as_ptr()) }, e[96..].try_into().unwrap()))
        .collect();
    status(P.bls12_381_g1_msm(&pairs), |r| unsafe { put(result, &r) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g2_add(p1: *const u8, p2: *const u8, result: *mut u8) -> i32 {
    let (a, b) = unsafe { (g2(p1), g2(p2)) };
    status(P.bls12_381_g2_add(a, b), |r| unsafe { put(result, &r) })
}

/// `pairs`: `num_pairs` entries of a G2 point (192 bytes) and a scalar (32 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g2_msm(
    pairs: *const u8,
    num_pairs: usize,
    result: *mut u8,
) -> i32 {
    let all = unsafe { bytes(pairs, num_pairs * 224) };
    let pairs: Vec<_> = all
        .chunks_exact(224)
        .map(|e| (unsafe { g2(e.as_ptr()) }, e[192..].try_into().unwrap()))
        .collect();
    status(P.bls12_381_g2_msm(&pairs), |r| unsafe { put(result, &r) })
}

/// `pairs`: `num_pairs` entries of G1 (96 bytes) and G2 (192 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_pairing(
    pairs: *const u8,
    num_pairs: usize,
    verified: *mut bool,
) -> i32 {
    let all = unsafe { bytes(pairs, num_pairs * 288) };
    let pairs: Vec<_> = all
        .chunks_exact(288)
        .map(|e| unsafe { (g1(e.as_ptr()), g2(e[96..].as_ptr())) })
        .collect();
    status(P.bls12_381_pairing_check(&pairs), |ok| unsafe {
        *verified = ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_map_fp_to_g1(fp: *const u8, result: *mut u8) -> i32 {
    let fp = unsafe { array::<48>(fp) };
    status(P.bls12_381_fp_to_g1(fp), |r| unsafe { put(result, &r) })
}

/// `fp2`: c0 then c1, 48 bytes each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_map_fp2_to_g2(fp2: *const u8, result: *mut u8) -> i32 {
    let [c0, c1] = split48::<2>(unsafe { array::<96>(fp2) });
    status(P.bls12_381_fp2_to_g2((c0, c1)), |r| unsafe {
        put(result, &r)
    })
}

/// A proof that does not verify and an invalid encoding are both `ZKVM_EFAIL`; the
/// guest's wrapper fails the precompile either way.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_kzg_point_eval(
    commitment: *const u8,
    z: *const u8,
    y: *const u8,
    proof: *const u8,
    verified: *mut bool,
) -> i32 {
    let (c, z, y, p) = unsafe {
        (
            array::<48>(commitment),
            array::<32>(z),
            array::<32>(y),
            array::<48>(proof),
        )
    };
    status(P.verify_kzg_proof(z, y, c, p), |()| unsafe {
        *verified = true
    })
}

// ---- P-256 -------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_secp256r1_verify(
    msg: *const u8,
    sig: *const u8,
    pubkey: *const u8,
    verified: *mut bool,
) -> i32 {
    let (m, s, k) = unsafe { (array::<32>(msg), array::<64>(sig), array::<64>(pubkey)) };
    unsafe { *verified = P.secp256r1_verify(m, s, k) };
    EOK
}

// ---- U256 opcode hooks -------------------------------------------------------------
// Little-endian limbs with the opcodes' semantics. `true` with `r` written when the
// provider takes the operation, `false` (nothing written) when the caller should
// compute it itself. `r` may alias an input.

unsafe fn limbs<'a>(p: *const u64) -> &'a [u64; 4] {
    unsafe { &*(p as *const [u64; 4]) }
}

unsafe fn hook(result: Option<[u64; 4]>, r: *mut u64) -> bool {
    match result {
        Some(v) => {
            unsafe { core::ptr::copy_nonoverlapping(v.as_ptr(), r, 4) };
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ethone_u256_addmod(
    a: *const u64,
    b: *const u64,
    m: *const u64,
    r: *mut u64,
) -> bool {
    unsafe { hook(P.addmod256_le(limbs(a), limbs(b), limbs(m)), r) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ethone_u256_mulmod(
    a: *const u64,
    b: *const u64,
    m: *const u64,
    r: *mut u64,
) -> bool {
    unsafe { hook(P.mulmod256_le(limbs(a), limbs(b), limbs(m)), r) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ethone_u256_div(a: *const u64, b: *const u64, r: *mut u64) -> bool {
    unsafe { hook(P.div256_le(limbs(a), limbs(b)), r) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ethone_u256_mod(a: *const u64, b: *const u64, r: *mut u64) -> bool {
    unsafe { hook(P.rem256_le(limbs(a), limbs(b)), r) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ethone_u256_sdiv(a: *const u64, b: *const u64, r: *mut u64) -> bool {
    unsafe { hook(P.sdiv256_le(limbs(a), limbs(b)), r) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ethone_u256_smod(a: *const u64, b: *const u64, r: *mut u64) -> bool {
    unsafe { hook(P.smod256_le(limbs(a), limbs(b)), r) }
}
