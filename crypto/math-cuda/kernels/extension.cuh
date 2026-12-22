// Each cubin is built for one extension ABI. The Cargo feature selects the
// field at compile time so loads, stores and field operations specialize.
#pragma once
#include "ext3.cuh"
#ifdef LAMBDA_VM_EXT4
#include "ext4.cuh"
#endif

namespace extension {

#ifdef LAMBDA_VM_EXT4
using namespace ext4;
using Fe = Fe4;
#else
using namespace ext3;
using Fe = Fe3;
__device__ __forceinline__ Fe square(const Fe &x) { return mul(x, x); }
#endif

constexpr int EXT_DEGREE = Fe::degree;

template <class E = Fe, class Word = uint64_t>
__device__ __forceinline__ E load(const Word *p, uint64_t stride = 1) {
    E result;
#pragma unroll
    for (int i = 0; i < E::degree; ++i) result[i] = p[i * stride];
    return result;
}

template <class E, class Word>
__device__ __forceinline__ void store(Word *p, const E &value, uint64_t stride = 1) {
#pragma unroll
    for (int i = 0; i < E::degree; ++i) p[i * stride] = value[i];
}

__device__ __forceinline__ Fe from_base(uint64_t value) {
    Fe result = zero();
    result[0] = value;
    return result;
}

__device__ __forceinline__ Fe add_base(Fe x, uint64_t y) {
    x[0] = goldilocks::add(x[0], y);
    return x;
}

__device__ __forceinline__ bool has_nonzero_limb(const Fe &value) {
    uint64_t acc = 0;
#pragma unroll
    for (int i = 0; i < EXT_DEGREE; ++i) acc |= value[i];
    return acc != 0;
}

} // namespace extension

using extension::EXT_DEGREE;
