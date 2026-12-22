#pragma once
#include "extension.cuh"
#include "ext3_inv.cuh"
#ifdef LAMBDA_VM_EXT4
#include "ext4_inv.cuh"
#endif

namespace extension {

using ext3_inv::gl_inv;
#ifndef LAMBDA_VM_EXT4
using ext3_inv::adj_norm;
#endif

template <class E>
__device__ __forceinline__ E invert(const E &value) {
    E adj;
    uint64_t norm;
    adj_norm(value, adj, norm);
    return mul_base(adj, gl_inv(norm));
}

template <int M, class E>
__device__ __forceinline__ uint64_t batch_inv(E (&values)[M]) {
    E adj[M];
    uint64_t norm[M], prefix[M];
#pragma unroll
    for (int j = 0; j < M; ++j) {
        adj_norm(values[j], adj[j], norm[j]);
        prefix[j] = j == 0 ? norm[0] : goldilocks::mul(prefix[j - 1], norm[j]);
    }

    uint64_t inv = gl_inv(prefix[M - 1]);
#pragma unroll
    for (int j = M - 1; j > 0; --j) {
        values[j] = mul_base(adj[j], goldilocks::mul(inv, prefix[j - 1]));
        inv = goldilocks::mul(inv, norm[j]);
    }
    values[0] = mul_base(adj[0], inv);
    return prefix[M - 1];
}

__device__ __forceinline__ Fe x_minus_z(uint64_t x, const uint64_t *z) {
    return add_base(neg(load(z)), x);
}

__device__ __forceinline__ Fe z_minus_x(uint64_t x, const uint64_t *z) {
    Fe value = load(z);
    value[0] = goldilocks::sub(value[0], x);
    return value;
}

} // namespace extension
