#pragma once
#include "ext4.cuh"
#include "ext3_inv.cuh"

namespace ext4 {

// Write x = A + Bv with A = x0 + x2 u, B = x1 + x3 u and u = v^2.
// Invert N = A^2 - u B^2 in Fp[u]/(u^2 - 7), using one base inversion.
__device__ __forceinline__ void adj_norm(const Fe4 &x, Fe4 &adj, uint64_t &norm) {
    using goldilocks::add;
    using goldilocks::mul;
    using goldilocks::sub;
    uint64_t c7 = mul_by_7(x[2]);
    uint64_t d7 = mul_by_7(x[3]);
    uint64_t n0 = sub(dot<2>({x[0], x[2]}, {x[0], c7}), mul(x[1], add(d7, d7)));
    uint64_t n1 = sub(mul(add(x[0], x[0]), x[2]), dot<2>({x[1], x[3]}, {x[1], d7}));
    norm = sub(mul(n0, n0), mul_by_7(mul(n1, n1)));

    uint64_t m1 = goldilocks::neg(n1);
    uint64_t m1_7 = mul_by_7(m1);
    adj = make(dot<2>({x[0], x[2]}, {n0, m1_7}),
               goldilocks::neg(dot<2>({x[1], x[3]}, {n0, m1_7})),
               dot<2>({x[0], x[2]}, {m1, n0}),
               goldilocks::neg(dot<2>({x[1], x[3]}, {m1, n0})));
}

} // namespace ext4
