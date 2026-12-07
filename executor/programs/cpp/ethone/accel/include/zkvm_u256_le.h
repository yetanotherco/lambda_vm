/*
 * zkvm_u256_le.h -- ziskethone's little-endian U256 ABI, the arithmetic its
 * evmone patch (patches/03-evmone-zisk-u256-abi.patch) calls, on LambdaVM.
 *
 * Adapted from ziskethone (cpp-guest/zisk/zkvm_u256_le.h, commit d5c2900),
 * Copyright (c) 2025 SilentSig Switzerland GmbH, licensed MIT OR Apache-2.0.
 * Same type and signatures for the twelve arithmetic operations; the compare,
 * bitwise, shift and byte operations of ZisK's header are not provided (the
 * patch does not call them; plain C is as fast here).
 *
 * Defined in liblambda_accel.a: ADDMOD, MULMOD, DIV, MOD, SDIV, SMOD (and the
 * two divmods) are the Rust guest's opcode hooks, one ARITH256 call each or a
 * few instructions for a small divisor; add, sub, mul and exp are limb
 * arithmetic. EVM semantics: a zero divisor or modulus gives zero, SDIV of
 * -2^255 by -1 wraps. Results may alias inputs; any alignment; always
 * ZKVM_EOK.
 */
#ifndef ZKVM_U256_LE_H
#define ZKVM_U256_LE_H

#include "zkvm_accelerators.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 256-bit unsigned integer as four 64-bit limbs, limbs[0] least significant. */
typedef struct { uint64_t limbs[4]; } zkvm_u256_le;

zkvm_status zkvm_u256_le_add(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* result);
zkvm_status zkvm_u256_le_sub(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* result);
zkvm_status zkvm_u256_le_mul(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* result);
zkvm_status zkvm_u256_le_addmod(const zkvm_u256_le* a, const zkvm_u256_le* b, const zkvm_u256_le* n,
                                zkvm_u256_le* result);
zkvm_status zkvm_u256_le_mulmod(const zkvm_u256_le* a, const zkvm_u256_le* b, const zkvm_u256_le* n,
                                zkvm_u256_le* result);
zkvm_status zkvm_u256_le_exp(const zkvm_u256_le* base, const zkvm_u256_le* exponent,
                             zkvm_u256_le* result);
zkvm_status zkvm_u256_le_div(const zkvm_u256_le* a, const zkvm_u256_le* b,
                             zkvm_u256_le* quotient);
zkvm_status zkvm_u256_le_mod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                             zkvm_u256_le* remainder);
zkvm_status zkvm_u256_le_divmod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                                zkvm_u256_le* quotient, zkvm_u256_le* remainder);
zkvm_status zkvm_u256_le_sdiv(const zkvm_u256_le* a, const zkvm_u256_le* b,
                              zkvm_u256_le* quotient);
zkvm_status zkvm_u256_le_smod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                              zkvm_u256_le* remainder);
zkvm_status zkvm_u256_le_sdivmod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                                 zkvm_u256_le* quotient, zkvm_u256_le* remainder);

#ifdef __cplusplus
}
#endif

#endif /* ZKVM_U256_LE_H */
