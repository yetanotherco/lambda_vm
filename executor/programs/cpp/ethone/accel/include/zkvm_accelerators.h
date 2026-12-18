/*
 * zkvm_accelerators.h -- the Ethereum Foundation zkVM cryptographic-accelerator C
 * interface (github.com/eth-act/zkevm-standards, c-interface-accelerators), as
 * ziskethone's C++ guest uses it, for LambdaVM.
 *
 * Adapted from ziskethone (cpp-guest/zisk/zkvm_accelerators.h, commit d5c2900),
 * Copyright (c) 2025 SilentSig Switzerland GmbH, licensed MIT OR Apache-2.0.
 * Types and signatures are unchanged, so ziskethone's adapters (keccak_zisk.cpp,
 * sha256_zisk.cpp, secp256k1.cpp, ...) compile against this header as they are.
 *
 * Every function is defined in liblambda_accel.a (../rust, built by ../build.sh):
 * the Rust block guest's crypto provider behind a C ABI, so the C++ guest makes
 * the VM calls the Rust guest makes. ZisK's version is `csrs` thunks the ZisK
 * transpiler rewrites; there are none here. Differences from ZisK:
 *   - zkvm_keccak_f1600 is an ordinary function, a software permutation (the VM
 *     hashes whole buffers and has no bare-permutation call).
 *   - zkvm_secp256k1_verify always returns ZKVM_EFAIL (nothing in the guest
 *     calls it).
 *   - zkvm_modexp has no 1056-byte operand limit.
 * The archive allocates through the guest runtime's malloc, calloc (which must
 * zero-fill: LLVM turns Rust's zeroed allocations into it) and aligned_alloc, and
 * expects the runtime's _start and memcpy/memmove/memset/memcmp (its Rust runtime
 * crate is built with the external-runtime feature).
 * Status: ZKVM_EOK with the result written; ZKVM_EFAIL for an input the
 * precompile refuses. A check that runs and fails (a pairing, a signature, a
 * KZG proof that does not verify) is ZKVM_EOK with *verified = false.
 * Operands may sit at any alignment and an output may alias an input.
 */
#ifndef ZKVM_ACCELERATORS_H
#define ZKVM_ACCELERATORS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#if defined(__cplusplus) && __cplusplus >= 201103L
  #define ALIGN8 alignas(8)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
  #define ALIGN8 _Alignas(8)
#else
  #define ALIGN8
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- status ------------------------------------------------------------ */
typedef enum {
    ZKVM_EOK   = 0,
    ZKVM_EFAIL = -1
} zkvm_status;

/* ---- fixed-size byte arrays (8-byte aligned) --------------------------- */
typedef struct { ALIGN8 uint8_t data[16];  } zkvm_bytes_16;
typedef struct { ALIGN8 uint8_t data[32];  } zkvm_bytes_32;
typedef struct { ALIGN8 uint8_t data[48];  } zkvm_bytes_48;
typedef struct { ALIGN8 uint8_t data[64];  } zkvm_bytes_64;
typedef struct { ALIGN8 uint8_t data[96];  } zkvm_bytes_96;
typedef struct { ALIGN8 uint8_t data[128]; } zkvm_bytes_128;
typedef struct { ALIGN8 uint8_t data[192]; } zkvm_bytes_192;

/* ---- hashes ------------------------------------------------------------ */
typedef zkvm_bytes_32 zkvm_keccak256_hash;
typedef zkvm_bytes_32 zkvm_sha256_hash;
typedef zkvm_bytes_32 zkvm_ripemd160_hash;

/* ---- secp256k1 --------------------------------------------------------- */
typedef zkvm_bytes_32 zkvm_secp256k1_hash;
typedef zkvm_bytes_64 zkvm_secp256k1_signature;   /* r(32) || s(32), big-endian */
typedef zkvm_bytes_64 zkvm_secp256k1_pubkey;      /* x(32) || y(32), big-endian */

/* ---- secp256r1 (P-256) ------------------------------------------------- */
typedef zkvm_bytes_32 zkvm_secp256r1_hash;
typedef zkvm_bytes_64 zkvm_secp256r1_signature;
typedef zkvm_bytes_64 zkvm_secp256r1_pubkey;

/* ---- BN254 (alt_bn128) ------------------------------------------------- */
typedef zkvm_bytes_64  zkvm_bn254_g1_point;
typedef zkvm_bytes_128 zkvm_bn254_g2_point;
typedef zkvm_bytes_32  zkvm_bn254_scalar;
typedef struct { zkvm_bn254_g1_point g1; zkvm_bn254_g2_point g2; } zkvm_bn254_pairing_pair;

/* ---- BLS12-381 --------------------------------------------------------- */
typedef zkvm_bytes_96  zkvm_bls12_381_g1_point;
typedef zkvm_bytes_192 zkvm_bls12_381_g2_point;
typedef zkvm_bytes_32  zkvm_bls12_381_scalar;
typedef zkvm_bytes_48  zkvm_bls12_381_fp;
typedef zkvm_bytes_96  zkvm_bls12_381_fp2;
typedef struct { zkvm_bls12_381_g1_point point; zkvm_bls12_381_scalar scalar; } zkvm_bls12_381_g1_msm_pair;
typedef struct { zkvm_bls12_381_g2_point point; zkvm_bls12_381_scalar scalar; } zkvm_bls12_381_g2_msm_pair;
typedef struct { zkvm_bls12_381_g1_point g1; zkvm_bls12_381_g2_point g2; } zkvm_bls12_381_pairing_pair;

/* ---- BLAKE2f ----------------------------------------------------------- */
typedef zkvm_bytes_64  zkvm_blake2f_state;
typedef zkvm_bytes_128 zkvm_blake2f_message;
typedef zkvm_bytes_16  zkvm_blake2f_offset;

/* ---- KZG (EIP-4844) ---------------------------------------------------- */
typedef zkvm_bytes_48 zkvm_kzg_commitment;
typedef zkvm_bytes_48 zkvm_kzg_proof;
typedef zkvm_bytes_32 zkvm_kzg_field_element;

/* ---- functions --------------------------------------------------------- */
/* Keccak-256 through the Rust guest's provider: a cache of repeated 20-, 32- and
 * 64-byte inputs and the empty input, then one Keccak-256 call (ECALL -5). */
zkvm_status lambda_accel_keccak256(const uint8_t* data, size_t len, zkvm_keccak256_hash* output);
#if !defined(LAMBDA_ACCEL_KECCAK_CACHED) && defined(__riscv)
/* The Keccak-256 call inline, no cache and no Rust call: on the 15 bench blocks
 * 2 % fewer cycles and 1.8 M fewer DMA rows than the cached path, and no slower
 * to prove. Define LAMBDA_ACCEL_KECCAK_CACHED for the cached path everywhere.
 * The VM refuses operands whose 136-byte block windows or 32-byte digest cross
 * a 2^32 boundary of the low address word; those take lambda_accel_keccak256,
 * which hashes heap copies. */
static inline zkvm_status zkvm_keccak256(const uint8_t* data, size_t len,
                                         zkvm_keccak256_hash* output) {
    const uint64_t top = 1ull << 32;
    const uint64_t in_lo = (uint64_t)(uintptr_t)data & (top - 1);
    const uint64_t out_lo = (uint64_t)(uintptr_t)output & (top - 1);
    if (__builtin_expect(len < top && in_lo + 136 * (len / 136 + 1) <= top && out_lo + 32 <= top, 1)) {
        register const uint8_t* a0 __asm__("a0") = data;
        register size_t a1 __asm__("a1") = len;
        register zkvm_keccak256_hash* a2 __asm__("a2") = output;
        register long a7 __asm__("a7") = -5;
        __asm__ volatile("ecall" : : "r"(a0), "r"(a1), "r"(a2), "r"(a7) : "memory");
        return ZKVM_EOK;
    }
    return lambda_accel_keccak256(data, len, output);
}
#else
zkvm_status zkvm_keccak256(const uint8_t* data, size_t len, zkvm_keccak256_hash* output);
#endif
/* Keccak-f[1600] permutation, in place on the raw 25-word state (no sponge or
 * padding), in software. Any alignment. Always ZKVM_EOK. */
zkvm_status zkvm_keccak_f1600(uint64_t* state);
zkvm_status zkvm_sha256(const uint8_t* data, size_t len, zkvm_sha256_hash* output);
zkvm_status zkvm_ripemd160(const uint8_t* data, size_t len, zkvm_ripemd160_hash* output);

zkvm_status zkvm_secp256k1_verify(const zkvm_secp256k1_hash* msg,
                                  const zkvm_secp256k1_signature* sig,
                                  const zkvm_secp256k1_pubkey* pubkey, bool* verified);
zkvm_status zkvm_secp256k1_ecrecover(const zkvm_secp256k1_hash* msg,
                                     const zkvm_secp256k1_signature* sig,
                                     uint8_t recid, zkvm_secp256k1_pubkey* output);
zkvm_status zkvm_secp256r1_verify(const zkvm_secp256r1_hash* msg,
                                  const zkvm_secp256r1_signature* sig,
                                  const zkvm_secp256r1_pubkey* pubkey, bool* verified);

/* Modular exponentiation (precompile 0x05): base^exp mod modulus as mod_len
 * big-endian bytes to output (0 for a zero modulus). Any operand length. */
zkvm_status zkvm_modexp(const uint8_t* base, size_t base_len,
                        const uint8_t* exp, size_t exp_len,
                        const uint8_t* modulus, size_t mod_len, uint8_t* output);

zkvm_status zkvm_bn254_g1_add(const zkvm_bn254_g1_point* p1, const zkvm_bn254_g1_point* p2,
                              zkvm_bn254_g1_point* result);
zkvm_status zkvm_bn254_g1_mul(const zkvm_bn254_g1_point* point, const zkvm_bn254_scalar* scalar,
                              zkvm_bn254_g1_point* result);
/* BN254 pairing check, any num_pairs (0 is true). Each G2 point in the EIP-197
 * order x.imag || x.real || y.imag || y.real. ZKVM_EFAIL for an invalid point. */
zkvm_status zkvm_bn254_pairing(const zkvm_bn254_pairing_pair* pairs, size_t num_pairs, bool* verified);

zkvm_status zkvm_blake2f(uint32_t rounds, zkvm_blake2f_state* h,
                         const zkvm_blake2f_message* m, const zkvm_blake2f_offset* t, uint8_t f);

zkvm_status zkvm_kzg_point_eval(const zkvm_kzg_commitment* commitment,
                                const zkvm_kzg_field_element* z, const zkvm_kzg_field_element* y,
                                const zkvm_kzg_proof* proof, bool* verified);

zkvm_status zkvm_bls12_g1_add(const zkvm_bls12_381_g1_point* p1, const zkvm_bls12_381_g1_point* p2,
                              zkvm_bls12_381_g1_point* result);
zkvm_status zkvm_bls12_g1_msm(const zkvm_bls12_381_g1_msm_pair* pairs, size_t num_pairs,
                              zkvm_bls12_381_g1_point* result);
zkvm_status zkvm_bls12_g2_add(const zkvm_bls12_381_g2_point* p1, const zkvm_bls12_381_g2_point* p2,
                              zkvm_bls12_381_g2_point* result);
zkvm_status zkvm_bls12_g2_msm(const zkvm_bls12_381_g2_msm_pair* pairs, size_t num_pairs,
                              zkvm_bls12_381_g2_point* result);
/* BLS12-381 pairing check, num_pairs >= 1 (evmone rejects empty input first).
 * G2 points are x.c0 || x.c1 || y.c0 || y.c1, as in EIP-2537. */
zkvm_status zkvm_bls12_pairing(const zkvm_bls12_381_pairing_pair* pairs, size_t num_pairs, bool* verified);
zkvm_status zkvm_bls12_map_fp_to_g1(const zkvm_bls12_381_fp* field_element,
                                    zkvm_bls12_381_g1_point* result);
zkvm_status zkvm_bls12_map_fp2_to_g2(const zkvm_bls12_381_fp2* field_element,
                                     zkvm_bls12_381_g2_point* result);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ZKVM_ACCELERATORS_H */
