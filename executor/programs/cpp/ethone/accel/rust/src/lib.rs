//! The EF zkVM accelerator C interface (`../include/zkvm_accelerators.h`, the
//! signatures ziskethone's C++ guest calls) on LambdaVM, as one static archive.
//!
//! Every function but ECRECOVER and the bare Keccak-f permutation delegates to
//! the Rust block guest's provider, `LambdaVmEcsmCrypto`
//! (`crypto/ethrex-crypto`), so the C++ guest makes exactly the VM calls the
//! Rust guest makes: Keccak-256 (ECALL −5, behind its cache), SHA-256 (−1 a
//! block), MODEXP and P-256 (ARITH256 −13/−14/−15), BN254 (−17 for G1 mul,
//! the −21/−22 field calls for add and the pairing), BLS12-381 and KZG (the
//! −19/−20 field calls). RIPEMD-160 and BLAKE2F are the trait's software.
//! ECRECOVER returns the key, not its address, so it is the provider's
//! `recover_key` (crate-private there) restated in `ecrecover.rs`: one ECREC
//! call (−12), k256 in software when the call bails. `zkvm_evm_jumpdest_bitmap`
//! (`../include/zkvm_evm.h`) is the JUMPDEST-analysis call (−23), `jumpdest.rs`;
//! the `zkvm_u256_le_*` arithmetic (`../include/zkvm_u256_le.h`) is `u256.rs`.
//!
//! Status: `ZKVM_EOK` (0) with the result written; `ZKVM_EFAIL` (−1) for an
//! input the precompile refuses (nothing written). A check that runs and fails
//! (a pairing or a signature that does not verify) is `ZKVM_EOK` with
//! `*verified = false`.
//!
//! Every pointer follows the header: the fixed-size operands point to their
//! full size, the variable ones to `len` bytes (any pointer when `len` is 0).
//! Inputs and outputs may sit at any alignment and may alias: each function
//! reads all its inputs before it writes.

#![allow(clippy::missing_safety_doc)]

mod ecrecover;
mod jumpdest;
mod keccakf;
mod u256;

use core::alloc::{GlobalAlloc, Layout};

use ethrex_crypto::{Crypto, CryptoError};
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;

const EOK: i32 = 0;
const EFAIL: i32 = -1;

unsafe extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn aligned_alloc(alignment: usize, size: usize) -> *mut u8;
}

/// Every Rust allocation in the archive comes from the C++ runtime's heap
/// (`malloc`, 16-byte aligned; `aligned_alloc` above that), so the guest's heap
/// has one owner. Nothing is freed: the runtime's heap is a bump allocator.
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

/// `len` bytes at `p`.
unsafe fn input<'a>(p: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(p, len) }
    }
}

/// The `N` bytes at `p`, copied (the operand may be unaligned or alias the
/// output).
unsafe fn read<const N: usize>(p: *const u8) -> [u8; N] {
    unsafe { core::ptr::read_unaligned(p.cast::<[u8; N]>()) }
}

unsafe fn write<const N: usize>(p: *mut u8, v: &[u8; N]) {
    unsafe { core::ptr::write_unaligned(p.cast::<[u8; N]>(), *v) }
}

/// A 48-byte field element from `s` (48 bytes).
fn fp(s: &[u8]) -> [u8; 48] {
    let mut f = [0; 48];
    f.copy_from_slice(&s[..48]);
    f
}

/// A G1 point, `x ‖ y`, 96 bytes.
type G1 = ([u8; 48], [u8; 48]);
/// A G2 point, `x.c0 ‖ x.c1 ‖ y.c0 ‖ y.c1`, 192 bytes.
type G2 = ([u8; 48], [u8; 48], [u8; 48], [u8; 48]);

fn g1(s: &[u8]) -> G1 {
    (fp(&s[..48]), fp(&s[48..96]))
}

fn g2(s: &[u8]) -> G2 {
    (
        fp(&s[..48]),
        fp(&s[48..96]),
        fp(&s[96..144]),
        fp(&s[144..192]),
    )
}

/// `Ok(r)` written to `out` with `EOK`; an error is `EFAIL`, nothing written.
unsafe fn status<const N: usize>(r: Result<[u8; N], CryptoError>, out: *mut u8) -> i32 {
    match r {
        Ok(v) => {
            unsafe { write(out, &v) };
            EOK
        }
        Err(_) => EFAIL,
    }
}

/// `Ok(b)` to `*verified` with `EOK`; an error (an input the check refuses)
/// is `EFAIL` with `*verified = false`.
unsafe fn check(r: Result<bool, CryptoError>, verified: *mut bool) -> i32 {
    let (s, v) = match r {
        Ok(b) => (EOK, b),
        Err(_) => (EFAIL, false),
    };
    unsafe { *verified = v };
    s
}

// ---- hashes ----------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_keccak256(data: *const u8, len: usize, output: *mut u8) -> i32 {
    unsafe { lambda_accel_keccak256(data, len, output) }
}

/// The same; the out-of-line path of the header's inline `zkvm_keccak256`
/// (the default unless `LAMBDA_ACCEL_KECCAK_CACHED`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lambda_accel_keccak256(
    data: *const u8,
    len: usize,
    output: *mut u8,
) -> i32 {
    let h = LambdaVmEcsmCrypto.keccak256(unsafe { input(data, len) });
    unsafe { write(output, &h) };
    EOK
}

/// Keccak-f[1600] on the 25 words at `state`, in place, in software: the VM
/// has no bare-permutation call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_keccak_f1600(state: *mut u64) -> i32 {
    let mut s: [u64; 25] = unsafe { core::ptr::read_unaligned(state.cast()) };
    keccakf::keccakf(&mut s);
    unsafe { core::ptr::write_unaligned(state.cast(), s) };
    EOK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_sha256(data: *const u8, len: usize, output: *mut u8) -> i32 {
    let h = LambdaVmEcsmCrypto.sha256(unsafe { input(data, len) });
    unsafe { write(output, &h) };
    EOK
}

/// The 20-byte digest in the last 20 of the 32 output bytes, 12 zero bytes
/// first (the EVM word).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_ripemd160(data: *const u8, len: usize, output: *mut u8) -> i32 {
    let h = LambdaVmEcsmCrypto.ripemd160(unsafe { input(data, len) });
    unsafe { write(output, &h) };
    EOK
}

// ---- secp256k1 / secp256r1 ---------------------------------------------------

/// The key `x ‖ y` (64 bytes big-endian) of the signature `r ‖ s` over the
/// hash `msg`, with `recid` 0 or 1 (R's y parity). `EFAIL`: `recid > 1`,
/// `r` or `s` outside `[1, N)`, or no key (R not on the curve, or the key
/// at infinity).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_secp256k1_ecrecover(
    msg: *const u8,
    sig: *const u8,
    recid: u8,
    output: *mut u8,
) -> i32 {
    let (msg, sig) = unsafe { (read::<32>(msg), read::<64>(sig)) };
    unsafe { status(ecrecover::recover_key(&sig, recid, &msg), output) }
}

/// Not provided: no LambdaVM call or provider method serves it, and no guest
/// path calls it. Always `EFAIL`, `*verified = false`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_secp256k1_verify(
    _msg: *const u8,
    _sig: *const u8,
    _pubkey: *const u8,
    verified: *mut bool,
) -> i32 {
    unsafe { *verified = false };
    EFAIL
}

/// P256VERIFY: `*verified` is the precompile's answer (false for any input it
/// refuses, as the precompile's empty output). Always `EOK`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_secp256r1_verify(
    msg: *const u8,
    sig: *const u8,
    pubkey: *const u8,
    verified: *mut bool,
) -> i32 {
    let (msg, sig, pk) = unsafe { (read::<32>(msg), read::<64>(sig), read::<64>(pubkey)) };
    let ok = LambdaVmEcsmCrypto.secp256r1_verify(&msg, &sig, &pk);
    unsafe { *verified = ok };
    EOK
}

// ---- MODEXP ------------------------------------------------------------------

/// `base^exp mod modulus` as `mod_len` big-endian bytes (0 for a zero
/// modulus). No length limit beyond memory. `output` may alias the inputs.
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
    let r = unsafe {
        LambdaVmEcsmCrypto.modexp(
            input(base, base_len),
            input(exp, exp_len),
            input(modulus, mod_len),
        )
    };
    match r {
        Ok(v) if v.len() == mod_len => {
            if mod_len > 0 {
                unsafe { core::ptr::copy(v.as_ptr(), output, mod_len) };
            }
            EOK
        }
        _ => EFAIL,
    }
}

// ---- BN254 -------------------------------------------------------------------

/// `p1 + p2`; `EFAIL` for a coordinate at or above `p` or a point off the
/// curve (the all-zero point is the identity).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bn254_g1_add(p1: *const u8, p2: *const u8, result: *mut u8) -> i32 {
    let (a, b) = unsafe { (read::<64>(p1), read::<64>(p2)) };
    unsafe { status(LambdaVmEcsmCrypto.bn254_g1_add(&a, &b), result) }
}

/// `[scalar] point`, the scalar a raw 256-bit big-endian integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bn254_g1_mul(
    point: *const u8,
    scalar: *const u8,
    result: *mut u8,
) -> i32 {
    let (p, k) = unsafe { (read::<64>(point), read::<32>(scalar)) };
    unsafe { status(LambdaVmEcsmCrypto.bn254_g1_mul(&p, &k), result) }
}

/// `∏ e(Pᵢ, Qᵢ) = 1` over `num_pairs` pairs of 192 bytes: G1 `x ‖ y`, then G2
/// in the EIP-197 order `x.im ‖ x.re ‖ y.im ‖ y.re`. `EFAIL` for an invalid
/// point (field, curve, G2 subgroup); no pairs is true.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bn254_pairing(
    pairs: *const u8,
    num_pairs: usize,
    verified: *mut bool,
) -> i32 {
    let Some(len) = num_pairs.checked_mul(192) else {
        unsafe { *verified = false };
        return EFAIL;
    };
    let bytes = unsafe { input(pairs, len) };
    let pairs: Vec<(&[u8], &[u8])> = bytes
        .chunks_exact(192)
        .map(|p| (&p[..64], &p[64..]))
        .collect();
    unsafe { check(LambdaVmEcsmCrypto.bn254_pairing_check(&pairs), verified) }
}

// ---- BLAKE2F -------------------------------------------------------------------

/// The BLAKE2b compression on the little-endian words of `h` (64 bytes), in
/// place, with message `m` (128 bytes), offset `t` (16 bytes) and final flag
/// `f`. `EFAIL` (nothing written) when `f` is neither 0 nor 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_blake2f(
    rounds: u32,
    h: *mut u8,
    m: *const u8,
    t: *const u8,
    f: u8,
) -> i32 {
    if f > 1 {
        return EFAIL;
    }
    fn words<const N: usize>(b: &[u8]) -> [u64; N] {
        core::array::from_fn(|i| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()))
    }
    let (hb, mb, tb) = unsafe { (read::<64>(h), read::<128>(m), read::<16>(t)) };
    let mut state: [u64; 8] = words(&hb);
    LambdaVmEcsmCrypto.blake2_compress(rounds, &mut state, words(&mb), words(&tb), f == 1);
    let mut out = [0u8; 64];
    for (o, w) in out.chunks_exact_mut(8).zip(state) {
        o.copy_from_slice(&w.to_le_bytes());
    }
    unsafe { write(h, &out) };
    EOK
}

// ---- KZG -------------------------------------------------------------------

/// EIP-4844's proof check (the versioned hash is the caller's): `EOK` with
/// `*verified` the answer for well-formed inputs, `EFAIL` with false for a
/// field element at or above r or an invalid commitment or proof point.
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
            read::<48>(commitment),
            read::<32>(z),
            read::<32>(y),
            read::<48>(proof),
        )
    };
    let r = match LambdaVmEcsmCrypto.verify_kzg_proof(&z, &y, &c, &p) {
        Ok(()) => Ok(true),
        Err(CryptoError::VerificationFailed) => Ok(false),
        Err(e) => Err(e),
    };
    unsafe { check(r, verified) }
}

// ---- BLS12-381 (EIP-2537 on packed 48-byte field elements) -------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g1_add(p1: *const u8, p2: *const u8, result: *mut u8) -> i32 {
    let (a, b) = unsafe { (read::<96>(p1), read::<96>(p2)) };
    unsafe { status(LambdaVmEcsmCrypto.bls12_381_g1_add(g1(&a), g1(&b)), result) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g2_add(p1: *const u8, p2: *const u8, result: *mut u8) -> i32 {
    let (a, b) = unsafe { (read::<192>(p1), read::<192>(p2)) };
    unsafe { status(LambdaVmEcsmCrypto.bls12_381_g2_add(g2(&a), g2(&b)), result) }
}

/// `Σ [kᵢ] Pᵢ` over `num_pairs` entries of a G1 point (96 bytes) and a 32-byte
/// big-endian scalar; every point checked in the subgroup.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g1_msm(
    pairs: *const u8,
    num_pairs: usize,
    result: *mut u8,
) -> i32 {
    let Some(len) = num_pairs.checked_mul(128) else {
        return EFAIL;
    };
    let pairs: Vec<(G1, [u8; 32])> = unsafe { input(pairs, len) }
        .chunks_exact(128)
        .map(|e| (g1(&e[..96]), e[96..].try_into().unwrap()))
        .collect();
    unsafe { status(LambdaVmEcsmCrypto.bls12_381_g1_msm(&pairs), result) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_g2_msm(
    pairs: *const u8,
    num_pairs: usize,
    result: *mut u8,
) -> i32 {
    let Some(len) = num_pairs.checked_mul(224) else {
        return EFAIL;
    };
    let pairs: Vec<(G2, [u8; 32])> = unsafe { input(pairs, len) }
        .chunks_exact(224)
        .map(|e| (g2(&e[..192]), e[192..].try_into().unwrap()))
        .collect();
    unsafe { status(LambdaVmEcsmCrypto.bls12_381_g2_msm(&pairs), result) }
}

/// `∏ e(Pᵢ, Qᵢ) = 1` over `num_pairs` entries of G1 (96 bytes) then G2 (192).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_pairing(
    pairs: *const u8,
    num_pairs: usize,
    verified: *mut bool,
) -> i32 {
    let Some(len) = num_pairs.checked_mul(288) else {
        unsafe { *verified = false };
        return EFAIL;
    };
    let pairs: Vec<(G1, G2)> = unsafe { input(pairs, len) }
        .chunks_exact(288)
        .map(|e| (g1(&e[..96]), g2(&e[96..])))
        .collect();
    unsafe { check(LambdaVmEcsmCrypto.bls12_381_pairing_check(&pairs), verified) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_map_fp_to_g1(field_element: *const u8, result: *mut u8) -> i32 {
    let u = unsafe { read::<48>(field_element) };
    unsafe { status(LambdaVmEcsmCrypto.bls12_381_fp_to_g1(&u), result) }
}

/// `field_element` is `c0 ‖ c1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zkvm_bls12_map_fp2_to_g2(
    field_element: *const u8,
    result: *mut u8,
) -> i32 {
    let u = unsafe { read::<96>(field_element) };
    unsafe {
        status(
            LambdaVmEcsmCrypto.bls12_381_fp2_to_g2((fp(&u[..48]), fp(&u[48..]))),
            result,
        )
    }
}
