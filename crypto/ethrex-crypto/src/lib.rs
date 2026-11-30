//! LambdaVM crypto provider for ethrex's EVM.
//!
//! Implements ethrex's `Crypto` trait with LambdaVM precompile acceleration and
//! is injected into the ethrex guest (`Arc::new(LambdaVmEcsmCrypto)` →
//! `execution_program`). Living in the lambda_vm repo (not in ethrex) means
//! accelerator changes don't require an ethrex PR.
//!
//! Accelerated today:
//! - `keccak256`: one `keccak256` VM call per hash (riscv64; the sponge over the
//!   `keccak_permute` precompile for the rare buffer the call refuses; on host
//!   software keccak for tests), with a bounded cache of
//!   repeated 20-, 32- and 64-byte inputs and the empty input (`keccak_cache`).
//! - `secp256k1_ecrecover`: one ECREC precompile call recovers the key
//!   (riscv64). When it bails, the key is recovered in software with k256, as
//!   ethrex's own trait default does, and on the host always so.
//!
//! In software here, with no VM call (arkworks BLS12-381, pure Rust):
//! - `verify_kzg_proof`, the KZG point evaluation precompile `0x0a` (`kzg`);
//! - the seven BLS12-381 precompiles of EIP-2537, `0x0b`-`0x11` (`bls`).
//!
//! Every other `Crypto` method inherits the trait default (vetted pure-Rust
//! crates: `ark-bn254`, `p256`, `sha2`, `ripemd`, …). The host tests check both
//! families against ethrex's native backends, c-kzg and blst (`src/tests`,
//! `testdata/`), and the host reference in `tooling/ethrex-tests` links them
//! (`kzg_backend_linked`, `bls_backend_linked`).

// The host's software keccak; the guest hashes through the keccak256 call.
#[cfg(not(target_arch = "riscv64"))]
use ethrex_crypto::keccak::keccak_hash;
use ethrex_crypto::{Crypto, CryptoError};
use k256::elliptic_curve::group::prime::PrimeCurveAffine;
use k256::elliptic_curve::ops::{Invert, LinearCombination, Reduce};
use k256::elliptic_curve::point::DecompressPoint;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::elliptic_curve::PrimeField;
use k256::{AffinePoint, FieldBytes, ProjectivePoint, Scalar, U256};

/// LambdaVM crypto provider — inject via `Arc::new(LambdaVmEcsmCrypto)`.
#[derive(Debug)]
pub struct LambdaVmEcsmCrypto;

impl Crypto for LambdaVmEcsmCrypto {
    fn secp256k1_ecrecover(
        &self,
        sig: &[u8; 64],
        recid: u8,
        msg: &[u8; 32],
    ) -> Result<[u8; 32], CryptoError> {
        let pk_bytes = recover_key(sig, recid, msg)?;
        Ok(self.keccak256(&pk_bytes))
    }

    /// KZG point evaluation (`0x0a`) in software: [`kzg::verify_kzg_proof`].
    fn verify_kzg_proof(
        &self,
        z: &[u8; 32],
        y: &[u8; 32],
        commitment: &[u8; 48],
        proof: &[u8; 48],
    ) -> Result<(), CryptoError> {
        kzg::verify_kzg_proof(commitment, z, y, proof)
    }

    /// G1ADD (`0x0b`) in software: [`bls::g1_add`].
    fn bls12_381_g1_add(&self, a: G1Bytes, b: G1Bytes) -> Result<[u8; 96], CryptoError> {
        bls::g1_add(a, b)
    }

    /// G1MSM (`0x0c`) in software: [`bls::g1_msm`].
    fn bls12_381_g1_msm(&self, pairs: &[(G1Bytes, [u8; 32])]) -> Result<[u8; 96], CryptoError> {
        bls::g1_msm(pairs)
    }

    /// G2ADD (`0x0d`) in software: [`bls::g2_add`].
    fn bls12_381_g2_add(&self, a: G2Bytes, b: G2Bytes) -> Result<[u8; 192], CryptoError> {
        bls::g2_add(a, b)
    }

    /// G2MSM (`0x0e`) in software: [`bls::g2_msm`].
    fn bls12_381_g2_msm(&self, pairs: &[(G2Bytes, [u8; 32])]) -> Result<[u8; 192], CryptoError> {
        bls::g2_msm(pairs)
    }

    /// PAIRING_CHECK (`0x0f`) in software: [`bls::pairing_check`].
    fn bls12_381_pairing_check(&self, pairs: &[(G1Bytes, G2Bytes)]) -> Result<bool, CryptoError> {
        bls::pairing_check(pairs)
    }

    /// MAP_FP_TO_G1 (`0x10`) in software: [`bls::map_fp_to_g1`].
    fn bls12_381_fp_to_g1(&self, fp: &[u8; 48]) -> Result<[u8; 96], CryptoError> {
        bls::map_fp_to_g1(fp)
    }

    /// MAP_FP2_TO_G2 (`0x11`) in software: [`bls::map_fp2_to_g2`].
    fn bls12_381_fp2_to_g2(&self, fp2: ([u8; 48], [u8; 48])) -> Result<[u8; 192], CryptoError> {
        bls::map_fp2_to_g2(fp2)
    }

    fn keccak256(&self, input: &[u8]) -> [u8; 32] {
        // riscv64 guest: the keccak256 VM call (`keccak256_via_lambdavm`), behind a bounded
        // cache of the short inputs the guest hashes repeatedly (`keccak_cache`).
        #[cfg(target_arch = "riscv64")]
        return KECCAK_CACHE.keccak256(input, keccak256_via_lambdavm);
        // host (tests / non-guest): software keccak — the precompile syscall
        // isn't available off-target.
        #[cfg(not(target_arch = "riscv64"))]
        return keccak_hash(input);
    }
}

mod bls;
mod kzg;

use bls::{G1Bytes, G2Bytes};

// ── ECDSA secp256k1 recovery via the ECREC precompile ───────────────────────

/// Recover the uncompressed public key bytes (X‖Y, 64 bytes) from a 64-byte
/// signature, recovery id, and 32-byte message hash. Used by the ECRECOVER
/// precompile (0x01) and by every transaction's sender recovery.
///
/// Returns the raw 64-byte key; the caller is responsible for hashing it.
/// Keeping keccak out of this function lets `secp256k1_ecrecover` route the
/// hash through `self.keccak256`, which uses the keccak256 call on riscv64
/// instead of always falling back to software.
///
/// On riscv64 one ECREC call recovers the key. When it bails (an invalid
/// signature, one of the rare inputs its chains cannot represent, or any call
/// the prover chooses to bail on: a bail is not proven), [`software_ecrecover`]
/// decides. A bail is never returned as an error.
///
/// The software path makes no VM call: no HINT and no ECSM call, which the word
/// memory format does not prove, so a signature the ECREC call bails on never
/// makes a block unprovable under it. The honest ECREC call bails on `r` or `s`
/// outside `[1, N)` and on an `r` that is no curve point's x, which the software
/// path refuses before any scalar multiplication, and on `z ≡ 0 (mod N)` and
/// `x(u1·G) = x(u2·R)`, which cost it one two-term scalar multiplication (about
/// 1.64 M guest cycles).
fn recover_key(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> Result<[u8; 64], CryptoError> {
    #[cfg(target_arch = "riscv64")]
    if let Some(pk) = ecrec_call(sig, recid, msg) {
        return Ok(pk);
    }
    software_ecrecover(sig, recid, msg)
}

/// The key from the ECREC precompile, or `None` when the call bailed (status 1).
///
/// `None` means "recompute in software", never "invalid signature": nothing proves
/// a bail, so a prover may bail on a valid signature, and only the software path
/// (which the caller runs on `None`) may decide that a signature is invalid.
///
/// A status-0 answer is proven by the ECREC chip: `Q = u1·G + u2·R` with `u1`, `u2`
/// the scalars of `(r, s, z)` mod N and `R` the curve point with x = r and the
/// requested parity. A bail proves nothing and changes nothing: the caller recovers
/// the key in software exactly as it does without the precompile, so a prover that
/// bails on a valid signature only costs the guest cycles. The call reads the
/// signature and hash in place (big-endian, the precompile's encoding) and writes the
/// key big-endian, the order the address hash takes.
///
/// Operands the VM would refuse (the signature and hash overlapping, one of the three
/// not 8-aligned, or crossing a `2^32` address-word boundary) are copied to an
/// 8-aligned place on the stack first, so the call reaches the precompile whatever
/// the caller's buffers; a copy that still does not fit takes the software path, so
/// the call can never stop the VM. The status starts nonzero, so a call that wrote
/// nothing reads as a bail rather than as the key `(0, 0)`.
#[cfg(target_arch = "riscv64")]
fn ecrec_call(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> Option<[u8; 64]> {
    use lambda_vm_syscalls::syscalls;
    #[repr(C, align(8))]
    struct Out([u8; 72]);
    /// The signature and the hash, 8-aligned and apart.
    #[repr(C, align(8))]
    struct Operands {
        sig: [u8; 64],
        msg: [u8; 32],
    }
    let mut out = Out([0u8; 72]);
    out.0[64] = 1;
    let parity = u64::from(recid & 1);
    if syscalls::ecrecover_fits(&out.0, sig, msg) {
        syscalls::ecrecover(&mut out.0, sig, msg, parity);
    } else {
        let copy = Operands {
            sig: *sig,
            msg: *msg,
        };
        if !syscalls::ecrecover_fits(&out.0, &copy.sig, &copy.msg) {
            return None;
        }
        syscalls::ecrecover(&mut out.0, &copy.sig, &copy.msg, parity);
    }
    if out.0[64..] != [0u8; 8] {
        return None;
    }
    let mut pk = [0u8; 64];
    pk.copy_from_slice(&out.0[..64]);
    Some(pk)
}

/// The key `pk = r⁻¹·(s·R − z·G)` in software (k256), step for step ethrex's own
/// recovery (its `Crypto` trait default without libsecp256k1): `r` and `s` must be
/// in `[1, N)` (else `InvalidSignature`), `R` is the curve point with x = r and the
/// recovery id's parity (none: `RecoveryFailed`), and a key at infinity is
/// `RecoveryFailed`. This path decides every signature the ECREC call does not
/// recover, and it makes no VM call.
///
/// A recovery id of 2 or 3 would mean `R.x = r + N` (probability ~2^-128; never
/// for the precompile). It is not handled: only the low bit is read, so recovery
/// ids 2 and 3 decompress the point with x = r exactly as 0 and 1 do (as the ECREC
/// call does, which is passed `recid & 1`).
fn software_ecrecover(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> Result<[u8; 64], CryptoError> {
    let r_bytes = <&FieldBytes>::from(&sig[..32]);
    let s_bytes = <&FieldBytes>::from(&sig[32..]);

    // Parse r and s as scalars, rejecting values >= the curve order.
    let r: Option<Scalar> = Scalar::from_repr(*r_bytes).into();
    let s: Option<Scalar> = Scalar::from_repr(*s_bytes).into();
    let (Some(r), Some(s)) = (r, s) else {
        return Err(CryptoError::InvalidSignature);
    };
    if r.is_zero().into() || s.is_zero().into() {
        return Err(CryptoError::InvalidSignature);
    }

    // Decompress R from r and the recovery-id parity bit.
    let y_is_odd = (recid & 1) != 0;
    let r_point: Option<AffinePoint> =
        AffinePoint::decompress(r_bytes, u8::from(y_is_odd).into()).into();
    let Some(r_point) = r_point else {
        return Err(CryptoError::RecoveryFailed);
    };

    let z = <Scalar as Reduce<U256>>::reduce_bytes(&FieldBytes::from(*msg));
    let r_inv: Option<Scalar> = r.invert_vartime().into();
    let Some(r_inv) = r_inv else {
        return Err(CryptoError::RecoveryFailed);
    };
    let u1 = -(r_inv * z);
    let u2 = r_inv * s;
    let pk_affine = ProjectivePoint::lincomb(
        &ProjectivePoint::GENERATOR,
        &u1,
        &ProjectivePoint::from(r_point),
        &u2,
    )
    .to_affine();
    if bool::from(pk_affine.is_identity()) {
        return Err(CryptoError::RecoveryFailed);
    }

    // SEC1 uncompressed: 0x04 || X(32) || Y(32). Return X‖Y for the caller to hash.
    let uncompressed = pk_affine.to_encoded_point(false);
    let mut pk_bytes = [0u8; 64];
    pk_bytes.copy_from_slice(&uncompressed.as_bytes()[1..65]);
    Ok(pk_bytes)
}

// ── Keccak-256 over the keccak_permute precompile (riscv64 guest) ───────────

#[cfg(any(target_arch = "riscv64", test))]
mod keccak_cache;

#[cfg(target_arch = "riscv64")]
static KECCAK_CACHE: keccak_cache::GuestCache = keccak_cache::GuestCache::new();

/// Keccak-256 sponge with an injected permutation function.
///
/// Keccak-f[1600], rate 1088 bits (136 bytes), capacity 512 bits.
/// Padding: `0x01 ... 0x80` (multi-rate, last bit set). The state is a
/// 25-element u64 array; bytes are absorbed into the state via little-endian
/// XOR (matching the standard Keccak byte-to-lane mapping).
///
/// Gated to `riscv64 | test` so the generic function is available to the host
/// unit tests without being dead code in the non-test host build.
#[cfg(any(target_arch = "riscv64", test))]
fn keccak256_with_permute<F: FnMut(&mut [u64; 25])>(input: &[u8], mut permute: F) -> [u8; 32] {
    const RATE: usize = 136;

    let mut state;
    if cfg!(target_endian = "little") && input.len() < RATE {
        state = [0u64; 25];
        // SAFETY: the local state is initialized, writable, and disjoint from
        // input. Its 200-byte allocation exceeds this <136-byte copy. On LE
        // hosts these bytes are exactly Keccak's little-endian lane encoding.
        unsafe {
            core::ptr::copy_nonoverlapping(
                input.as_ptr(),
                state.as_mut_ptr().cast::<u8>(),
                input.len(),
            );
        }
        state[input.len() / 8] |= 1u64 << (8 * (input.len() % 8));
        state[RATE / 8 - 1] |= 0x80u64 << 56;
        permute(&mut state);
    } else {
        let rest = if let Some((first, rest)) = input.split_at_checked(RATE) {
            // The first block absorbed into the zero state is the block itself: its
            // lanes are written straight into the state, with the capacity lanes
            // zero, instead of zeroing 200 bytes and then XORing the block in.
            state = core::array::from_fn(|i| {
                if i < RATE / 8 {
                    let mut buf = [0u8; 8];
                    buf.copy_from_slice(&first[8 * i..8 * i + 8]);
                    u64::from_le_bytes(buf)
                } else {
                    0
                }
            });
            permute(&mut state);
            rest
        } else {
            state = [0u64; 25];
            input
        };
        let mut blocks = rest.chunks_exact(RATE);
        for block in &mut blocks {
            absorb_block(&mut state, block);
            permute(&mut state);
        }

        // Final block with multi-rate padding, absorbed straight into the lanes: the
        // remainder's whole lanes from the input, its last 0..=7 bytes and the 0x01 pad
        // byte assembled into one lane, then the 0x80 pad bit on byte RATE - 1. The same
        // XORs as padding a zeroed RATE-byte copy of the remainder, without the copy:
        // this runs once per hash, and the guest hashes every trie node.
        let mut lanes = blocks.remainder().chunks_exact(8);
        let mut lane = 0;
        for chunk in &mut lanes {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(chunk);
            state[lane] ^= u64::from_le_bytes(buf);
            lane += 1;
        }
        let tail = lanes.remainder();
        let mut last = 0x01u64 << (8 * tail.len());
        if !tail.is_empty() && input.len() >= 8 {
            // The input's last eight bytes end with the tail: load them as one lane and
            // shift out the bytes before the tail, instead of assembling the tail a byte
            // at a time. (On a little-endian target this path only sees inputs of a
            // full block or more.)
            let mut word = [0u8; 8];
            word.copy_from_slice(&input[input.len() - 8..]);
            last |= u64::from_le_bytes(word) >> (64 - 8 * tail.len());
        } else {
            for (i, byte) in tail.iter().enumerate() {
                last |= u64::from(*byte) << (8 * i);
            }
        }
        state[lane] ^= last;
        state[RATE / 8 - 1] ^= 0x80u64 << 56;
        permute(&mut state);
    }

    // Squeeze the first 32 bytes (four lanes) as little-endian.
    let mut output = [0u8; 32];
    for (i, lane) in state.iter().take(4).enumerate() {
        output[i * 8..i * 8 + 8].copy_from_slice(&lane.to_le_bytes());
    }
    output
}

/// Keccak-256 via LambdaVM (riscv64 guest only): one `keccak256` call that
/// absorbs, pads, permutes and squeezes in the VM, or — when the buffer or the
/// output would cross a 2^32 address-word boundary, which the call refuses — the
/// sponge above over the `keccak_permute` syscall.
#[cfg(target_arch = "riscv64")]
fn keccak256_via_lambdavm(input: &[u8]) -> [u8; 32] {
    use lambda_vm_syscalls::syscalls;
    let mut out = [0u8; 32];
    if syscalls::keccak256_fits(input, &out) {
        syscalls::keccak256(input, &mut out);
        return out;
    }
    keccak256_with_permute(input, |s| syscalls::keccak_permute(s))
}

/// XOR one rate-sized block of bytes into the state lanes (little-endian).
#[cfg(any(target_arch = "riscv64", test))]
fn absorb_block(state: &mut [u64; 25], block: &[u8]) {
    for (lane, chunk) in state.iter_mut().zip(block.chunks_exact(8)) {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(chunk);
        *lane ^= u64::from_le_bytes(buf);
    }
}

#[cfg(test)]
mod tests;
