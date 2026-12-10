// The fused zerocheck's grid pass (`zc_grid01` in sumcheck.cu) with each
// exported table's constraint program compiled to straight-line code
// (`zc_codegen.rs`). Launch arguments, point ownership, the corner check and
// the per-block partials are `zc_grid01`'s, minus the program and slot file.

#include "goldilocks.cuh"
#include "ext3.cuh"

using ext3::Fe3;

__device__ __forceinline__ Fe3 load_ext(const uint64_t *p) {
    return ext3::make(p[0], p[1], p[2]);
}

// sumcheck.cu's `grid_value`, verbatim.
__device__ __forceinline__ uint64_t grid_value(const uint64_t *__restrict__ column, uint64_t x,
                                               uint64_t q, uint64_t a, uint64_t b,
                                               uint64_t stride) {
    uint64_t f00 = column[x * stride];
    uint64_t f01 = column[(x + q) * stride];
    uint64_t f10 = column[(x + 2 * q) * stride];
    uint64_t f11 = column[(x + 3 * q) * stride];
    uint64_t da = goldilocks::sub(f10, f00);
    uint64_t db = goldilocks::sub(f01, f00);
    uint64_t dab = goldilocks::sub(goldilocks::sub(f11, f10), db);
    uint64_t v = f00;
    if (a) v = goldilocks::add(v, goldilocks::mul(da, a));
    if (b) v = goldilocks::add(v, goldilocks::mul(db, b));
    if (a && b) v = goldilocks::add(v, goldilocks::mul(dab, goldilocks::mul(a, b)));
    return v;
}

struct ZcGridPoint {
    const uint64_t *const *factors;
    const uint64_t *betas;
    uint64_t x, q, a, b, stride;

    __device__ __forceinline__ uint64_t factor(uint32_t column) const {
        return grid_value(factors[column], x, q, a, b, stride);
    }
    __device__ __forceinline__ Fe3 beta(uint32_t root) const {
        return load_ext(betas + (uint64_t)root * 3);
    }
};

template <typename Walk>
__device__ __forceinline__ void zc_compiled_grid(
    const uint64_t *const *factors, uint64_t q, const uint64_t *betas, const uint64_t *points,
    const uint64_t *eq_r, uint64_t *partials, unsigned long long *violation,
    uint32_t keep_corners, uint64_t stride) {
    uint64_t point = points[blockIdx.y];
    uint64_t a = point & 0xFFFFFFFFull;
    uint64_t b = point >> 32;
    bool corner = a < 2 && b < 2;
    Fe3 acc = ext3::zero();
    for (uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; x < q;
         x += (uint64_t)gridDim.x * blockDim.x) {
        ZcGridPoint args{factors, betas, x, q, a, b, stride};
        Fe3 c = Walk{}(args);
        if (corner && !keep_corners) {
            Fe3 k = ext3::canonical(c);
            if (k.a | k.b | k.c) {
                atomicMin(violation, (unsigned long long)(a * 2 * q + b * q + x));
            }
            continue;
        }
        acc = ext3::add(acc, ext3::mul(load_ext(eq_r + x * 3), c));
    }

    extern __shared__ uint64_t shared[];
    shared[threadIdx.x * 3 + 0] = acc.a;
    shared[threadIdx.x * 3 + 1] = acc.b;
    shared[threadIdx.x * 3 + 2] = acc.c;
    __syncthreads();
    for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            Fe3 sum = ext3::add(load_ext(shared + threadIdx.x * 3),
                                load_ext(shared + (threadIdx.x + width) * 3));
            shared[threadIdx.x * 3 + 0] = sum.a;
            shared[threadIdx.x * 3 + 1] = sum.b;
            shared[threadIdx.x * 3 + 2] = sum.c;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint64_t at = ((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * 3;
        partials[at + 0] = shared[0];
        partials[at + 1] = shared[1];
        partials[at + 2] = shared[2];
    }
}

#define ZC_COMPILED_GRID(name)                                                                   \
    extern "C" __global__ __launch_bounds__(256) void name(                                     \
        const uint64_t *const *__restrict__ factors, uint64_t q,                               \
        const uint64_t *__restrict__ betas, const uint64_t *__restrict__ points,               \
        const uint64_t *__restrict__ eq_r, uint64_t *__restrict__ partials,                    \
        unsigned long long *__restrict__ violation, uint32_t keep_corners, uint64_t stride) {  \
        zc_compiled_grid<name##_walk>(factors, q, betas, points, eq_r, partials, violation,    \
                                      keep_corners, stride);                                    \
    }

#include "zc_grid_generated.cuh"
