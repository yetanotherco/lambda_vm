// Goldilocks quartic extension Fp[v]/(v^4 - 7), in host coordinate order.
#pragma once
#include "goldilocks.cuh"

namespace ext4 {

struct Fe4 {
    uint64_t limbs[4];
    static constexpr int degree = 4;

    __device__ __forceinline__ const uint64_t &operator[](int i) const { return limbs[i]; }
    __device__ __forceinline__ uint64_t &operator[](int i) { return limbs[i]; }
};

static_assert(sizeof(Fe4) == 32 && alignof(Fe4) == alignof(uint64_t));

__device__ __forceinline__ Fe4 make(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return {{a, b, c, d}};
}

__device__ __forceinline__ Fe4 zero() { return {}; }
__device__ __forceinline__ Fe4 one() { return make(1, 0, 0, 0); }

__device__ __forceinline__ Fe4 add(Fe4 x, const Fe4 &y) {
#pragma unroll
    for (int i = 0; i < Fe4::degree; ++i) x[i] = goldilocks::add(x[i], y[i]);
    return x;
}

__device__ __forceinline__ Fe4 sub(Fe4 x, const Fe4 &y) {
#pragma unroll
    for (int i = 0; i < Fe4::degree; ++i) x[i] = goldilocks::sub(x[i], y[i]);
    return x;
}

__device__ __forceinline__ Fe4 neg(Fe4 x) {
#pragma unroll
    for (int i = 0; i < Fe4::degree; ++i) x[i] = goldilocks::neg(x[i]);
    return x;
}

__device__ __forceinline__ Fe4 mul_base(Fe4 x, uint64_t s) {
#pragma unroll
    for (int i = 0; i < Fe4::degree; ++i) x[i] = goldilocks::mul(x[i], s);
    return x;
}

__device__ __forceinline__ Fe4 canonical(Fe4 x) {
#pragma unroll
    for (int i = 0; i < Fe4::degree; ++i) x[i] = goldilocks::canonical(x[i]);
    return x;
}

__device__ __forceinline__ uint64_t mul_by_7(uint64_t x) {
    uint64_t twice = goldilocks::add(x, x);
    uint64_t four = goldilocks::add(twice, twice);
    return goldilocks::sub(goldilocks::add(four, four), x);
}

// Add the full 128-bit product a * b into the 192-bit sum (lo, hi, overflow) by one carry chain.
__device__ __forceinline__ void mac_wide(uint64_t &lo, uint64_t &hi, uint32_t &overflow, uint64_t a,
                                         uint64_t b) {
    asm("mad.lo.cc.u64 %0, %3, %4, %0;\n\t"
        "madc.hi.cc.u64 %1, %3, %4, %1;\n\t"
        "addc.u32 %2, %2, 0;"
        : "+l"(lo), "+l"(hi), "+r"(overflow)
        : "l"(a), "l"(b));
}

// Sum N full-width products and fold the carry count back with 2^128 = EPSILON^2 mod p.
// The sum (lo, hi, overflow) is the exact integer, so the result does not depend on how it
// is accumulated; the carry chain replaces per-product compares.
template <int N>
__device__ __forceinline__ uint64_t dot(const uint64_t (&x)[N], const uint64_t (&y)[N]) {
    uint64_t lo = x[0] * y[0];
    uint64_t hi = __umul64hi(x[0], y[0]);
    uint32_t overflow = 0;
#pragma unroll
    for (int i = 1; i < N; ++i) mac_wide(lo, hi, overflow, x[i], y[i]);

    uint64_t reduced = goldilocks::reduce128(lo, hi);
    constexpr uint64_t eps_sq = goldilocks::EPSILON * goldilocks::EPSILON;
#pragma unroll
    for (int i = 0; i < N - 1; ++i) {
        if (i < static_cast<int>(overflow)) reduced = goldilocks::add_no_canonicalize(reduced, eps_sq);
    }
    return reduced;
}

__device__ __forceinline__ Fe4 mul(const Fe4 &x, const Fe4 &y) {
    const uint64_t y1_7 = mul_by_7(y[1]);
    const uint64_t y2_7 = mul_by_7(y[2]);
    const uint64_t y3_7 = mul_by_7(y[3]);
    return make(dot<4>(x.limbs, {y[0], y3_7, y2_7, y1_7}),
                dot<4>(x.limbs, {y[1], y[0], y3_7, y2_7}),
                dot<4>(x.limbs, {y[2], y[1], y[0], y3_7}),
                dot<4>(x.limbs, {y[3], y[2], y[1], y[0]}));
}

__device__ __forceinline__ Fe4 square(const Fe4 &x) {
    const uint64_t a2 = goldilocks::add(x[0], x[0]);
    const uint64_t b2 = goldilocks::add(x[1], x[1]);
    const uint64_t c7 = mul_by_7(x[2]);
    const uint64_t d7 = mul_by_7(x[3]);
    const uint64_t d14 = goldilocks::add(d7, d7);
    return make(dot<3>({x[0], x[1], x[2]}, {x[0], d14, c7}),
                dot<2>({a2, x[2]}, {x[1], d14}),
                dot<3>({a2, x[1], x[3]}, {x[2], x[1], d7}),
                dot<2>({a2, b2}, {x[3], x[2]}));
}

} // namespace ext4
