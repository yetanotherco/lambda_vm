//! LambdaVM crypto provider for ethrex's EVM.
//!
//! Implements ethrex's `Crypto` trait with LambdaVM precompile acceleration and
//! is injected into the ethrex guest (`Arc::new(LambdaVmEcsmCrypto)` →
//! `execution_program`). Living in the lambda_vm repo (not in ethrex) means
//! accelerator changes don't require an ethrex PR.
//!
//! Accelerated today:
//! - `keccak256`: one `keccak256` VM call per hash (riscv64; on heap copies for
//!   the rare buffer the call refuses; on host software keccak for tests), with
//!   a bounded cache of
//!   repeated 20-, 32- and 64-byte inputs and the empty input (`keccak_cache`).
//! - `secp256k1_ecrecover`: one ECREC precompile call recovers the key, or
//!   proves that there is none (riscv64), after `r` and `s` are checked in
//!   range. When it bails, the key is recovered in software with k256, as
//!   ethrex's own trait default does, and on the host always so.
//! - `sha256`: one SHA-256 compression call per 64-byte block (riscv64).
//! - `mulmod256` and `modexp`: arithmetic calls on riscv64, with the trait's
//!   software defaults on the host and for buffers the calls cannot serve.
//! - The opcode hooks `addmod256_le`, `mulmod256_le`, `div256_le`,
//!   `rem256_le`, `sdiv256_le` and `smod256_le` (ADDMOD, MULMOD, DIV, MOD,
//!   SDIV, SMOD): one arithmetic call each on riscv64 (MULMOD two when neither
//!   operand is below the modulus); the cheap divisions and the host stay in
//!   ethrex's interpreter.
//! - `secp256r1_verify` (P256VERIFY, `0x100`): every field and scalar operation
//!   one ARITH256 call, a Jacobian joint ladder in guest code (riscv64).
//! - BN254 G1 add, G1 mul and the pairing check (`0x06`-`0x08`) use the VM's
//!   BN254 field calls.
//! - `verify_kzg_proof`: the KZG point evaluation precompile `0x0a` uses VM
//!   BLS12-381 field calls on riscv64 and arkworks on the host or as a fallback.
//! - The seven EIP-2537 precompiles (`0x0b`-`0x11`) use BLS12-381 field calls in
//!   the guest. Host tests cross-check them with the arkworks provider.
//!
//! Every other `Crypto` method inherits the trait default (vetted pure-Rust
//! crates: `sha2`, `ripemd`, …; `p256` on the host). The host tests check both
//! families against ethrex's native backends, c-kzg and blst (`src/tests`,
//! `testdata/`), and the host reference in `tooling/ethrex-tests` links them
//! (`kzg_backend_linked`, `bls_backend_linked`).

// The host's software keccak; the guest hashes through the keccak256 call.
#[cfg(not(target_arch = "riscv64"))]
use ethrex_crypto::keccak::keccak_hash;
use ethrex_crypto::{Crypto, CryptoError};

// One module a precompile family; the trait impl below delegates to them.
#[cfg(any(target_arch = "riscv64", test))]
mod arith;
mod bls;
#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
mod bls_fast;
#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
mod bn254;
#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
mod curve;
mod ecrecover;
mod keccak256;
mod kzg;
#[cfg(any(target_arch = "riscv64", test))]
mod secp256r1;
#[cfg(target_arch = "riscv64")]
mod sha256;
// The guest's KZG check on the VM's field calls; the host builds it for tests.
#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
mod kzg_fast;

#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
pub mod pairing_advice;
#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub mod pairing_witness_host;

use bls::{G1Bytes, G2Bytes};

#[cfg(any(target_arch = "riscv64", test))]
mod keccak_cache;

/// Unit tests run the exact guest algorithm against the original software
/// entry on the same decoded input, including the error kind and reason.
macro_rules! bls_call {
    ($op:ident, $($arg:expr),+) => {{
        #[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
        {
            let result = bls_fast::$op($($arg),+);
            #[cfg(test)]
            assert_eq!(
                result.as_ref().map_err(ToString::to_string),
                bls::$op($($arg),+).as_ref().map_err(ToString::to_string)
            );
            result
        }
        #[cfg(not(any(target_arch = "riscv64", test, feature = "pairing-witness-host")))]
        {
            bls::$op($($arg),+)
        }
    }};
}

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
        let pk_bytes = ecrecover::recover_key(sig, recid, msg)?;
        Ok(self.keccak256(&pk_bytes))
    }

    #[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
    fn bn254_g1_add(&self, a: &[u8], b: &[u8]) -> Result<[u8; 64], CryptoError> {
        bn254::add(a, b)
    }

    #[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
    fn bn254_g1_mul(&self, point: &[u8], scalar: &[u8]) -> Result<[u8; 64], CryptoError> {
        bn254::mul(point, scalar)
    }

    #[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
    fn bn254_pairing_check(&self, pairs: &[(&[u8], &[u8])]) -> Result<bool, CryptoError> {
        bn254_pairing_check_with_witness(pairs, None)
    }

    /// KZG point evaluation (`0x0a`): [`kzg::verify_kzg_proof`].
    fn verify_kzg_proof(
        &self,
        z: &[u8; 32],
        y: &[u8; 32],
        commitment: &[u8; 48],
        proof: &[u8; 48],
    ) -> Result<(), CryptoError> {
        kzg::verify_kzg_proof(commitment, z, y, proof)
    }

    /// G1ADD (`0x0b`).
    fn bls12_381_g1_add(&self, a: G1Bytes, b: G1Bytes) -> Result<[u8; 96], CryptoError> {
        bls_call!(g1_add, a, b)
    }

    /// G1MSM (`0x0c`).
    fn bls12_381_g1_msm(&self, pairs: &[(G1Bytes, [u8; 32])]) -> Result<[u8; 96], CryptoError> {
        bls_call!(g1_msm, pairs)
    }

    /// G2ADD (`0x0d`).
    fn bls12_381_g2_add(&self, a: G2Bytes, b: G2Bytes) -> Result<[u8; 192], CryptoError> {
        bls_call!(g2_add, a, b)
    }

    /// G2MSM (`0x0e`).
    fn bls12_381_g2_msm(&self, pairs: &[(G2Bytes, [u8; 32])]) -> Result<[u8; 192], CryptoError> {
        bls_call!(g2_msm, pairs)
    }

    /// PAIRING_CHECK (`0x0f`).
    fn bls12_381_pairing_check(&self, pairs: &[(G1Bytes, G2Bytes)]) -> Result<bool, CryptoError> {
        #[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
        {
            let result = bls12_381_pairing_check_with_witness(pairs, None);
            #[cfg(test)]
            assert_eq!(
                result.as_ref().map_err(ToString::to_string),
                bls::pairing_check(pairs)
                    .as_ref()
                    .map_err(ToString::to_string)
            );
            result
        }
        #[cfg(not(any(target_arch = "riscv64", test, feature = "pairing-witness-host")))]
        {
            bls::pairing_check(pairs)
        }
    }

    /// MAP_FP_TO_G1 (`0x10`).
    fn bls12_381_fp_to_g1(&self, fp: &[u8; 48]) -> Result<[u8; 96], CryptoError> {
        bls_call!(map_fp_to_g1, fp)
    }

    /// MAP_FP2_TO_G2 (`0x11`).
    fn bls12_381_fp2_to_g2(&self, fp2: ([u8; 48], [u8; 48])) -> Result<[u8; 192], CryptoError> {
        bls_call!(map_fp2_to_g2, fp2)
    }

    // riscv64 guest: the MULMOD opcode's 256-bit multiply-mod through one or two
    // ARITH256 calls (`arith`); on host the trait's software default. The
    // handler asks `mulmod256_le` first and comes here only when that leaves
    // the opcode to it.
    #[cfg(target_arch = "riscv64")]
    fn mulmod256(&self, a: &[u8; 32], b: &[u8; 32], m: &[u8; 32]) -> [u8; 32] {
        arith::mulmod256(a, b, m, &mut arith::Vm)
    }

    // riscv64 guest: the 256-bit opcode hooks on the stack's own little-endian
    // limbs, one arithmetic call each (`arith`); on host the trait's defaults,
    // which leave each opcode to ethrex's interpreter.
    #[cfg(target_arch = "riscv64")]
    fn addmod256_le(&self, a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> Option<[u64; 4]> {
        arith::addmod_le(a, b, m, &mut arith::Vm)
    }

    #[cfg(target_arch = "riscv64")]
    fn mulmod256_le(&self, a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> Option<[u64; 4]> {
        arith::mulmod_le(a, b, m, &mut arith::Vm)
    }

    #[cfg(target_arch = "riscv64")]
    fn div256_le(&self, a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
        arith::div_le(a, b, &mut arith::Vm)
    }

    #[cfg(target_arch = "riscv64")]
    fn rem256_le(&self, a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
        arith::rem_le(a, b, &mut arith::Vm)
    }

    #[cfg(target_arch = "riscv64")]
    fn sdiv256_le(&self, a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
        arith::sdiv_le(a, b, &mut arith::Vm)
    }

    #[cfg(target_arch = "riscv64")]
    fn smod256_le(&self, a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
        arith::smod_le(a, b, &mut arith::Vm)
    }

    // riscv64 guest: BLAKE2F (`0x09`) through one BLAKE2B call (ECALL -6) a
    // compression, however many rounds; on host the trait's software default.
    #[cfg(target_arch = "riscv64")]
    fn blake2_compress(&self, rounds: u32, h: &mut [u64; 8], m: [u64; 16], t: [u64; 2], f: bool) {
        lambda_vm_syscalls::blake2::compress(rounds, h, &m, &t, f);
    }

    // riscv64 guest: P256VERIFY (`0x100`) on ARITH256 calls (`secp256r1`); on
    // host, and for a call whose addresses the VM refuses, the trait's default
    // (the `p256` crate).
    #[cfg(target_arch = "riscv64")]
    fn secp256r1_verify(&self, msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> bool {
        secp256r1::verify(msg, sig, pk, &mut arith::Vm)
            .unwrap_or_else(|| arith::Software.secp256r1_verify(msg, sig, pk))
    }

    // riscv64 guest: MODEXP through the arithmetic calls.
    #[cfg(target_arch = "riscv64")]
    fn modexp(&self, base: &[u8], exp: &[u8], modulus: &[u8]) -> Result<Vec<u8>, CryptoError> {
        arith::modexp(base, exp, modulus, &mut arith::Vm)
    }

    fn keccak256(&self, input: &[u8]) -> [u8; 32] {
        // riscv64 guest: the keccak256 VM call (`keccak256_via_lambdavm`), behind a bounded
        // cache of the short inputs the guest hashes repeatedly (`keccak_cache`).
        #[cfg(target_arch = "riscv64")]
        return keccak256::KECCAK_CACHE.keccak256(input, keccak256::keccak256_via_lambdavm);
        // host (tests / non-guest): software keccak — the precompile syscall
        // isn't available off-target.
        #[cfg(not(target_arch = "riscv64"))]
        return keccak_hash(input);
    }

    #[cfg(target_arch = "riscv64")]
    fn sha256(&self, input: &[u8]) -> [u8; 32] {
        sha256::sha256(input)
    }
}

#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
/// Check a BN254 pairing product with optional residue advice.
pub fn bn254_pairing_check_with_witness(
    pairs: &[(&[u8], &[u8])],
    witness: Option<&pairing_advice::Witness>,
) -> Result<bool, CryptoError> {
    bn254::pairing(pairs, witness.and_then(pairing_advice::Witness::bn254))
}

#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
/// Check a BLS12-381 pairing product with optional residue advice.
pub fn bls12_381_pairing_check_with_witness(
    pairs: &[(G1Bytes, G2Bytes)],
    witness: Option<&pairing_advice::Witness>,
) -> Result<bool, CryptoError> {
    bls_fast::pairing_check(pairs, witness.and_then(pairing_advice::Witness::bls))
}

#[cfg(any(target_arch = "riscv64", test, feature = "pairing-witness-host"))]
/// Verify a KZG opening with optional residue advice.
pub fn verify_kzg_proof_with_witness(
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
    witness: Option<&pairing_advice::Witness>,
) -> Result<(), CryptoError> {
    kzg_fast::verify_kzg_proof(
        commitment,
        z,
        y,
        proof,
        witness.and_then(pairing_advice::Witness::kzg),
    )
    .unwrap_or_else(|| kzg::verify_in_software(commitment, z, y, proof))
}

#[cfg(test)]
mod tests;
