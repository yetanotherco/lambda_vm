// The fused zerocheck's walks compiled per table (`zc_codegen.rs`): the same
// launches as `zc_grid01` and `zc_round_gruen` in `sumcheck.cu` (same grid,
// same partials layout, same corner check), with the interpreter's node loop
// replaced by a generated straight-line walk that keeps its values in
// registers. Field sums are exact, so the partials are the interpreter's.

#include "goldilocks.cuh"
#include "ext3.cuh"

using ext3::Fe3;

__device__ __forceinline__ Fe3 zcc_load_ext(const uint64_t *p) { return ext3::make(p[0], p[1], p[2]); }

// ext3 op base (the base operand a constant-derived value).
__device__ __forceinline__ Fe3 zcc_add_eb(const Fe3 &x, uint64_t s) {
    return ext3::make(goldilocks::add(x.a, s), x.b, x.c);
}
__device__ __forceinline__ Fe3 zcc_sub_eb(const Fe3 &x, uint64_t s) {
    return ext3::make(goldilocks::sub(x.a, s), x.b, x.c);
}
__device__ __forceinline__ Fe3 zcc_sub_be(uint64_t s, const Fe3 &x) {
    return ext3::make(goldilocks::sub(s, x.a), goldilocks::neg(x.b), goldilocks::neg(x.c));
}

// Outlined ext3 multiply: one copy of the code a module, called from every
// walk, for the big programs (ZCC_OUTLINE_MUL): keeps ptxas' input linear in
// the program's multiplies.
__device__ __noinline__ Fe3 zcc_mul_ee_outlined(const Fe3 x, const Fe3 y) { return ext3::mul(x, y); }
#ifdef ZCC_OUTLINE_MUL
#define zcc_mul_ee zcc_mul_ee_outlined
#else
#define zcc_mul_ee ext3::mul
#endif

// The grid pass's factor at point (a, b) of group x (`grid_value`).
struct ZccGrid {
    const uint64_t *const *__restrict__ f;
    uint64_t x, q, a, b, stride;
    __device__ __forceinline__ uint64_t factor(uint32_t i) const {
        const uint64_t *column = f[i];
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
};

// A later round's factor at the integer node k: lo + k·(hi − lo).
struct ZccRound {
    const uint64_t *const *__restrict__ f;
    uint64_t j, half, k;
    __device__ __forceinline__ Fe3 factor(uint32_t i) const {
        const uint64_t *column = f[i];
        Fe3 lo = zcc_load_ext(column + j * 3);
        if (!k) return lo;
        Fe3 hi = zcc_load_ext(column + (j + half) * 3);
        return ext3::add(lo, ext3::mul_base(ext3::sub(hi, lo), k));
    }
};

__device__ __forceinline__ void zcc_block_reduce(Fe3 acc, uint64_t *__restrict__ d_partials,
                                                 uint64_t at) {
    extern __shared__ uint64_t shared[];
    shared[threadIdx.x * 3 + 0] = acc.a;
    shared[threadIdx.x * 3 + 1] = acc.b;
    shared[threadIdx.x * 3 + 2] = acc.c;
    __syncthreads();
    for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            Fe3 sum = ext3::add(zcc_load_ext(shared + threadIdx.x * 3),
                                zcc_load_ext(shared + (threadIdx.x + width) * 3));
            shared[threadIdx.x * 3 + 0] = sum.a;
            shared[threadIdx.x * 3 + 1] = sum.b;
            shared[threadIdx.x * 3 + 2] = sum.c;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        at *= 3;
        d_partials[at + 0] = shared[0];
        d_partials[at + 1] = shared[1];
        d_partials[at + 2] = shared[2];
    }
}

// `zc_grid01` with WALK(const ZccGrid &g, const uint64_t *betas) -> Fe3 `c`, launched
// point-major (`blockIdx.x` the point, `blockIdx.y` the chunk; see `ZCC_ROUND`).
#define ZCC_GRID(NAME, WALK)                                                                       \
    extern "C" __global__ __launch_bounds__(256) void NAME(                                        \
        const uint64_t *const *__restrict__ d_factors, uint64_t q,                                 \
        const uint64_t *__restrict__ d_betas, const uint64_t *__restrict__ d_points,               \
        const uint64_t *__restrict__ d_eq_r, uint64_t *__restrict__ d_partials,                    \
        unsigned long long *__restrict__ d_violation, uint32_t keep_corners, uint64_t stride) {    \
        uint64_t point = d_points[blockIdx.x];                                                     \
        ZccGrid g;                                                                                 \
        g.f = d_factors;                                                                           \
        g.q = q;                                                                                   \
        g.a = point & 0xFFFFFFFFull;                                                               \
        g.b = point >> 32;                                                                         \
        g.stride = stride;                                                                         \
        bool corner = g.a < 2 && g.b < 2;                                                          \
        Fe3 t_acc = ext3::zero();                                                                  \
        for (uint64_t x = (uint64_t)blockIdx.y * blockDim.x + threadIdx.x; x < q;                  \
             x += (uint64_t)gridDim.y * blockDim.x) {                                              \
            g.x = x;                                                                               \
            Fe3 c = WALK(g, d_betas);                                                              \
            if (corner && !keep_corners) {                                                         \
                Fe3 k = ext3::canonical(c);                                                        \
                if (k.a | k.b | k.c) {                                                             \
                    atomicMin(d_violation, (unsigned long long)(g.a * 2 * q + g.b * q + x));       \
                }                                                                                  \
                continue;                                                                          \
            }                                                                                      \
            t_acc = ext3::add(t_acc, ext3::mul(zcc_load_ext(d_eq_r + x * 3), c));                  \
        }                                                                                          \
        zcc_block_reduce(t_acc, d_partials, (uint64_t)blockIdx.x * gridDim.y + blockIdx.y);                                                       \
    }

// `zc_round_gruen` with WALK(const ZccRound &r, const uint64_t *betas) -> Fe3 `c`,
// launched node-major: `blockIdx.x` is the row (node or bus row) and
// `blockIdx.y` the cube chunk, so the blocks that read the same rows at
// different nodes run side by side and share their reads in L2. The partials
// keep `zc_round_gruen`'s layout: `(row · chunks + chunk)`.
#define ZCC_ROUND(NAME, WALK)                                                                      \
    extern "C" __global__ __launch_bounds__(256, 2) void NAME(                                     \
        const uint64_t *const *__restrict__ d_factors, uint64_t half,                              \
        const uint64_t *__restrict__ d_betas, const uint32_t *__restrict__ d_node_ints,            \
        uint32_t num_a, const uint64_t *__restrict__ d_eq_r,                                       \
        const uint64_t *__restrict__ d_eq_rho, const uint64_t *__restrict__ d_l,                   \
        uint64_t *__restrict__ d_partials) {                                                       \
        const uint32_t row = blockIdx.x;                                                           \
        const uint32_t chunk = blockIdx.y;                                                         \
        const uint32_t chunks = gridDim.y;                                                         \
        uint64_t start = (uint64_t)chunk * blockDim.x + threadIdx.x;                               \
        uint64_t step = (uint64_t)chunks * blockDim.x;                                             \
        Fe3 acc = ext3::zero();                                                                    \
        if (row < num_a) {                                                                         \
            ZccRound r;                                                                            \
            r.f = d_factors;                                                                       \
            r.half = half;                                                                         \
            r.k = d_node_ints[row];                                                                \
            for (uint64_t j = start; j < half; j += step) {                                        \
                r.j = j;                                                                           \
                Fe3 c = WALK(r, d_betas);                                                          \
                acc = ext3::add(acc, ext3::mul(zcc_load_ext(d_eq_r + j * 3), c));                  \
            }                                                                                      \
        } else {                                                                                   \
            uint64_t b = row - num_a;                                                              \
            for (uint64_t j = start; j < half; j += step) {                                        \
                acc = ext3::add(acc, ext3::mul(zcc_load_ext(d_eq_rho + j * 3),                     \
                                               zcc_load_ext(d_l + (j + b * half) * 3)));           \
            }                                                                                      \
        }                                                                                          \
        zcc_block_reduce(acc, d_partials, (uint64_t)row * chunks + chunk);                         \
    }
