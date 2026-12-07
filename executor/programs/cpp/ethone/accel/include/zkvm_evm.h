/*
 * zkvm_evm.h -- EVM helpers for the C++ guest on LambdaVM.
 *
 * Adapted from ziskethone (cpp-guest/zisk/zkvm_evm.h, commit d5c2900),
 * Copyright (c) 2025 SilentSig Switzerland GmbH, licensed MIT OR Apache-2.0.
 * Same signature and contract; defined in liblambda_accel.a on the JUMPDEST
 * analysis call (ECALL -23; needs an executor with PR #1040).
 */
#ifndef ZKVM_EVM_H
#define ZKVM_EVM_H

#include <stddef.h>
#include <stdint.h>

#include "zkvm_accelerators.h" /* zkvm_status */

#ifdef __cplusplus
extern "C" {
#endif

/* JUMPDEST analysis of EVM bytecode: writes ceil(size/64) little-endian words to
 * bitmap, bit i (word i/64, bit i%64) set iff code[i] is a JUMPDEST (0x5b) that is
 * not PUSH immediate data. Every word is written, including zero words, and the
 * last one in full (bits past size zero). The call reads code in whole 8-byte
 * words, up to size rounded up to 8; the bytes past size are ignored.
 *
 * ZKVM_EFAIL, nothing written, when the call does not take the operands: size 0
 * or above 131072, code or bitmap not 8-byte aligned or across a 2^32 boundary,
 * or the run's bitmap-word budget spent. The caller then analyses the code
 * itself. ZKVM_EOK otherwise. */
zkvm_status zkvm_evm_jumpdest_bitmap(const uint8_t* code, size_t size, uint64_t* bitmap);

#ifdef __cplusplus
}
#endif

#endif /* ZKVM_EVM_H */
