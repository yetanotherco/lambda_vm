// zkvm_u256_le_lambda.h: ziskethone's little-endian U256 ABI (zkvm_u256_le.h) on
// LambdaVM, for the evmone opcodes its patches route through it (ADD, SUB, MUL,
// DIV, SDIV, MOD, SMOD, ADDMOD, MULMOD, EXP).
//
// DIV, SDIV, MOD, SMOD, ADDMOD and MULMOD are the accelerator bindings' (accel/,
// one ARITH256 call or a cheap path for small divisors). ADD, SUB, MUL and EXP are
// inline intx arithmetic here: an out-of-line call per opcode costs more. intx's
// uint256 is four 64-bit words, least significant first, which is exactly
// zkvm_u256_le. Every result may alias an input.
#pragma once

#include <intx/intx.hpp>

#include "zkvm_accelerators.h"

typedef struct { uint64_t limbs[4]; } zkvm_u256_le;

// The bindings' symbols, under names that do not clash with the inline functions below.
extern "C" {
zkvm_status zkvm_u256_le_accel_addmod(const zkvm_u256_le*, const zkvm_u256_le*, const zkvm_u256_le*,
                                      zkvm_u256_le*) asm("zkvm_u256_le_addmod");
zkvm_status zkvm_u256_le_accel_mulmod(const zkvm_u256_le*, const zkvm_u256_le*, const zkvm_u256_le*,
                                      zkvm_u256_le*) asm("zkvm_u256_le_mulmod");
zkvm_status zkvm_u256_le_accel_div(const zkvm_u256_le*, const zkvm_u256_le*, zkvm_u256_le*) asm("zkvm_u256_le_div");
zkvm_status zkvm_u256_le_accel_mod(const zkvm_u256_le*, const zkvm_u256_le*, zkvm_u256_le*) asm("zkvm_u256_le_mod");
zkvm_status zkvm_u256_le_accel_sdiv(const zkvm_u256_le*, const zkvm_u256_le*, zkvm_u256_le*) asm("zkvm_u256_le_sdiv");
zkvm_status zkvm_u256_le_accel_smod(const zkvm_u256_le*, const zkvm_u256_le*, zkvm_u256_le*) asm("zkvm_u256_le_smod");
}

namespace zkvm_u256_le_lambda {
inline const intx::uint256& u(const zkvm_u256_le* x) noexcept {
    return *reinterpret_cast<const intx::uint256*>(x);
}
inline void put(zkvm_u256_le* r, const intx::uint256& v) noexcept {
    *reinterpret_cast<intx::uint256*>(r) = v;
}
}  // namespace zkvm_u256_le_lambda

#define ZKVM_U256_LE_LAMBDA static inline __attribute__((always_inline)) zkvm_status

ZKVM_U256_LE_LAMBDA zkvm_u256_le_add(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    put(r, u(a) + u(b));
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_sub(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    put(r, u(a) - u(b));
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_mul(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    put(r, u(a) * u(b));
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_div(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    return zkvm_u256_le_accel_div(a, b, r);
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_mod(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    return zkvm_u256_le_accel_mod(a, b, r);
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_sdiv(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    return zkvm_u256_le_accel_sdiv(a, b, r);
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_smod(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    return zkvm_u256_le_accel_smod(a, b, r);
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_addmod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                                        const zkvm_u256_le* n, zkvm_u256_le* r) {
    return zkvm_u256_le_accel_addmod(a, b, n, r);
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_mulmod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                                        const zkvm_u256_le* n, zkvm_u256_le* r) {
    return zkvm_u256_le_accel_mulmod(a, b, n, r);
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_exp(const zkvm_u256_le* base, const zkvm_u256_le* exponent,
                                     zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    put(r, intx::exp(u(base), u(exponent)));
    return ZKVM_EOK;
}

#undef ZKVM_U256_LE_LAMBDA
