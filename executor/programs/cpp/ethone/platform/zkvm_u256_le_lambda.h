// zkvm_u256_le_lambda.h: ziskethone's little-endian U256 ABI (zkvm_u256_le.h) on
// LambdaVM, for the evmone opcodes its patches route through it (ADD, SUB, MUL,
// DIV, SDIV, MOD, SMOD, ADDMOD, MULMOD, EXP).
//
// DIV, SDIV, MOD, SMOD, ADDMOD and MULMOD first ask the Rust crypto library's opcode
// hooks (the arithmetic calls, crypto/src/lib.rs), which decline the operands where
// software is cheaper or a call would be refused; the rest is portable intx
// arithmetic. intx's uint256 is four 64-bit words, least significant first, which
// is exactly zkvm_u256_le. EVM semantics: a zero divisor or modulus gives 0; every
// result may alias an input (each is computed before it is stored).
#pragma once

#include <intx/intx.hpp>

#include "zkvm_accelerators.h"

typedef struct { uint64_t limbs[4]; } zkvm_u256_le;

extern "C" {
bool ethone_u256_addmod(const uint64_t* a, const uint64_t* b, const uint64_t* m, uint64_t* r);
bool ethone_u256_mulmod(const uint64_t* a, const uint64_t* b, const uint64_t* m, uint64_t* r);
bool ethone_u256_div(const uint64_t* a, const uint64_t* b, uint64_t* r);
bool ethone_u256_mod(const uint64_t* a, const uint64_t* b, uint64_t* r);
bool ethone_u256_sdiv(const uint64_t* a, const uint64_t* b, uint64_t* r);
bool ethone_u256_smod(const uint64_t* a, const uint64_t* b, uint64_t* r);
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
    using namespace zkvm_u256_le_lambda;
    if (ethone_u256_div(a->limbs, b->limbs, r->limbs)) return ZKVM_EOK;
    put(r, u(b) != 0 ? u(a) / u(b) : intx::uint256{0});
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_mod(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    if (ethone_u256_mod(a->limbs, b->limbs, r->limbs)) return ZKVM_EOK;
    put(r, u(b) != 0 ? u(a) % u(b) : intx::uint256{0});
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_sdiv(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    if (ethone_u256_sdiv(a->limbs, b->limbs, r->limbs)) return ZKVM_EOK;
    put(r, u(b) != 0 ? intx::sdivrem(u(a), u(b)).quot : intx::uint256{0});
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_smod(const zkvm_u256_le* a, const zkvm_u256_le* b, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    if (ethone_u256_smod(a->limbs, b->limbs, r->limbs)) return ZKVM_EOK;
    put(r, u(b) != 0 ? intx::sdivrem(u(a), u(b)).rem : intx::uint256{0});
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_addmod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                                        const zkvm_u256_le* n, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    if (ethone_u256_addmod(a->limbs, b->limbs, n->limbs, r->limbs)) return ZKVM_EOK;
    put(r, u(n) != 0 ? intx::addmod(u(a), u(b), u(n)) : intx::uint256{0});
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_mulmod(const zkvm_u256_le* a, const zkvm_u256_le* b,
                                        const zkvm_u256_le* n, zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    if (ethone_u256_mulmod(a->limbs, b->limbs, n->limbs, r->limbs)) return ZKVM_EOK;
    put(r, u(n) != 0 ? intx::mulmod(u(a), u(b), u(n)) : intx::uint256{0});
    return ZKVM_EOK;
}
ZKVM_U256_LE_LAMBDA zkvm_u256_le_exp(const zkvm_u256_le* base, const zkvm_u256_le* exponent,
                                     zkvm_u256_le* r) {
    using namespace zkvm_u256_le_lambda;
    put(r, intx::exp(u(base), u(exponent)));
    return ZKVM_EOK;
}

#undef ZKVM_U256_LE_LAMBDA
