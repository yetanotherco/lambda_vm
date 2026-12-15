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

// An exact sum of wide products: lo + 2^64 hi + 2^128 top.
struct Wide {
    uint64_t lo, hi;
    uint32_t top;
};

__device__ __forceinline__ Wide wide(uint64_t a, uint64_t b) { return {a * b, __umul64hi(a, b), 0}; }

__device__ __forceinline__ void mac(Wide &s, uint64_t a, uint64_t b) { mac_wide(s.lo, s.hi, s.top, a, b); }

// 7 w = 8 w - w as integers; w.top < 2^28.
__device__ __forceinline__ Wide times7(const Wide &w) {
    const uint64_t lo8 = w.lo << 3;
    const uint64_t hi8 = (w.hi << 3) | (w.lo >> 61);
    const uint32_t top8 = (w.top << 3) | static_cast<uint32_t>(w.hi >> 61);
    Wide r;
    asm("sub.cc.u64 %0, %3, %6;\n\t"
        "subc.cc.u64 %1, %4, %7;\n\t"
        "subc.u32 %2, %5, %8;"
        : "=l"(r.lo), "=l"(r.hi), "=r"(r.top)
        : "l"(lo8), "l"(hi8), "r"(top8), "l"(w.lo), "l"(w.hi), "r"(w.top));
    return r;
}

// One reduction of the whole sum with 2^128 = -2^32 (mod p).
__device__ __forceinline__ uint64_t reduce(const Wide &s) {
    return goldilocks::sub(goldilocks::reduce128(s.lo, s.hi), static_cast<uint64_t>(s.top) << 32);
}

// The same 16 wide products as four dot products against 7-scaled limbs, but the wrapped
// terms are summed unreduced and scaled by 7 as integers, and each coefficient is reduced
// once. Equal to the dot form in the field; a non-canonical limb may differ in representation.
__device__ __forceinline__ Fe4 mul(const Fe4 &x, const Fe4 &y) {
    Wide c0 = wide(x[1], y[3]);
    mac(c0, x[2], y[2]);
    mac(c0, x[3], y[1]);
    c0 = times7(c0);
    mac(c0, x[0], y[0]);
    Wide c1 = wide(x[2], y[3]);
    mac(c1, x[3], y[2]);
    c1 = times7(c1);
    mac(c1, x[0], y[1]);
    mac(c1, x[1], y[0]);
    Wide c2 = times7(wide(x[3], y[3]));
    mac(c2, x[0], y[2]);
    mac(c2, x[1], y[1]);
    mac(c2, x[2], y[0]);
    Wide c3 = wide(x[0], y[3]);
    mac(c3, x[1], y[2]);
    mac(c3, x[2], y[1]);
    mac(c3, x[3], y[0]);
    return make(reduce(c0), reduce(c1), reduce(c2), reduce(c3));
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
