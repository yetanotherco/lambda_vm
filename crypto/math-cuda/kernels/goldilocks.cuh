// Goldilocks field on device. Ports `crypto/math/src/field/goldilocks.rs` one-to-one:
// - Representation: non-canonical u64 in [0, 2^64). Canonicalise only at boundaries.
// - Prime: 2^64 - 2^32 + 1.
// - Reduction: exploits 2^64 ≡ EPSILON (mod p) and 2^96 ≡ -1 (mod p).
//
// The arithmetic here must produce bit-identical u64 outputs to the CPU path so
// LDE parity tests can assert raw equality.

#pragma once
#include <cstdint>

namespace goldilocks {

__device__ constexpr uint64_t PRIME   = 0xFFFFFFFF00000001ULL;
__device__ constexpr uint64_t EPSILON = 0xFFFFFFFFULL;  // 2^32 - 1

__device__ __forceinline__ uint64_t add_no_canonicalize(uint64_t x, uint64_t y) {
    // Mirror of `add_no_canonicalize_trashing_input`: one add, one EPSILON bump on carry.
#if defined(__CUDA_ARCH__)
    uint64_t out;
    asm("{\n\t"
        ".reg .u64 s1, e1;\n\t"
        ".reg .u32 c1;\n\t"
        "add.cc.u64  s1, %1, %2;\n\t"
        "addc.u32    c1, 0, 0;\n\t"
        "sub.u32     c1, 0, c1;\n\t"
        "cvt.u64.u32 e1, c1;\n\t"
        "add.u64     %0, s1, e1;\n\t"
        "}\n\t"
        : "=l"(out) : "l"(x), "l"(y));
    return out;
#else
    uint64_t sum = x + y;
    return sum + (sum < x ? EPSILON : 0ULL);
#endif
}

__device__ __forceinline__ uint64_t add(uint64_t a, uint64_t b) {
    // Branchless hardware-carry Goldilocks add; RAW u64 bit-exact to CPU
    // `GoldilocksField::add` (formally verified in Lean 4 via `lambdasm`).
#if defined(__CUDA_ARCH__)
    uint64_t out;
    asm("{\n\t"
        ".reg .u64 s1, s2, e1, e2;\n\t"
        ".reg .u32 c1, c2;\n\t"
        "add.cc.u64  s1, %1, %2;\n\t"
        "addc.u32    c1, 0, 0;\n\t"
        "sub.u32     c1, 0, c1;\n\t"
        "cvt.u64.u32 e1, c1;\n\t"
        "add.cc.u64  s2, s1, e1;\n\t"
        "addc.u32    c2, 0, 0;\n\t"
        "sub.u32     c2, 0, c2;\n\t"
        "cvt.u64.u32 e2, c2;\n\t"
        "add.u64     %0, s2, e2;\n\t"
        "}\n\t"
        : "=l"(out) : "l"(a), "l"(b));
    return out;
#else
    uint64_t sum  = a + b;
    uint64_t over1 = (sum < a) ? EPSILON : 0ULL;
    uint64_t sum2 = sum + over1;
    uint64_t over2 = (sum2 < sum) ? EPSILON : 0ULL;
    return sum2 + over2;
#endif
}

__device__ __forceinline__ uint64_t sub(uint64_t a, uint64_t b) {
    // Branchless hardware-borrow Goldilocks sub; RAW u64 bit-exact to CPU
    // `GoldilocksField::sub` (formally verified in Lean 4 via `lambdasm`).
#if defined(__CUDA_ARCH__)
    uint64_t out;
    asm("{\n\t"
        ".reg .u64 d1, d2, e1, e2;\n\t"
        ".reg .u32 b1, b2;\n\t"
        "sub.cc.u64  d1, %1, %2;\n\t"
        "subc.u32    b1, 0, 0;\n\t"
        "cvt.u64.u32 e1, b1;\n\t"
        "sub.cc.u64  d2, d1, e1;\n\t"
        "subc.u32    b2, 0, 0;\n\t"
        "cvt.u64.u32 e2, b2;\n\t"
        "sub.u64     %0, d2, e2;\n\t"
        "}\n\t"
        : "=l"(out) : "l"(a), "l"(b));
    return out;
#else
    uint64_t diff  = a - b;
    uint64_t under1 = (a < b) ? EPSILON : 0ULL;
    uint64_t diff2 = diff - under1;
    uint64_t under2 = (diff2 > diff) ? EPSILON : 0ULL;
    return diff2 - under2;
#endif
}

__device__ __forceinline__ uint64_t reduce128(uint64_t lo, uint64_t hi) {
    // Branchless 128->64 Goldilocks reduction; RAW u64 bit-exact to CPU
    // `GoldilocksField::reduce128` (formally verified in Lean 4 via `lambdasm`).
#if defined(__CUDA_ARCH__)
    uint64_t out;
    asm("{\n\t"
        ".reg .u64 hihi64, t0, adj, t1, red, csh;\n\t"
        ".reg .u32 hilo, hihi, adj32, c32;\n\t"
        "mov.b64      {hilo, hihi}, %2;\n\t"
        "cvt.u64.u32  hihi64, hihi;\n\t"
        "sub.cc.u64   t0, %1, hihi64;\n\t"
        "subc.u32     adj32, 0, 0;\n\t"
        "cvt.u64.u32  adj, adj32;\n\t"
        "sub.u64      t0, t0, adj;\n\t"
        "mul.wide.u32 t1, hilo, 0xffffffff;\n\t"
        "add.cc.u64   red, t0, t1;\n\t"
        "addc.u32     c32, 0, 0;\n\t"
        "sub.u32      c32, 0, c32;\n\t"
        "cvt.u64.u32  csh, c32;\n\t"
        "add.u64      %0, red, csh;\n\t"
        "}\n\t"
        : "=l"(out) : "l"(lo), "l"(hi));
    return out;
#else
    uint64_t x_hi_hi = hi >> 32;
    uint64_t x_hi_lo = hi & EPSILON;

    // 2^96 ≡ -1 (mod p): subtract x_hi_hi from lo, EPSILON-correct on borrow.
    uint64_t t0 = lo - x_hi_hi;
    if (lo < x_hi_hi) t0 -= EPSILON;

    // 2^64 ≡ EPSILON (mod p): x_hi_lo * EPSILON = (x_hi_lo << 32) - x_hi_lo.
    uint64_t t1 = (x_hi_lo << 32) - x_hi_lo;

    return add_no_canonicalize(t0, t1);
#endif
}

__device__ __forceinline__ uint64_t mul(uint64_t a, uint64_t b) {
    uint64_t lo = a * b;
    uint64_t hi = __umul64hi(a, b);
    return reduce128(lo, hi);
}

__device__ __forceinline__ uint64_t neg(uint64_t a) {
    // `a` may be non-canonical. Canonicalise first, then p - a (or 0).
    uint64_t canon = (a >= PRIME) ? (a - PRIME) : a;
    return canon == 0 ? 0 : (PRIME - canon);
}

__device__ __forceinline__ uint64_t canonical(uint64_t a) {
    return (a >= PRIME) ? (a - PRIME) : a;
}

}  // namespace goldilocks
