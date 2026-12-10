// Standalone KAT + micro-benchmark for ext3::dot3 variants (measure-only).
// Build: nvcc -O3 -std=c++17 -arch sm_120 -I<kernels> ptx_dot3_bench.cu
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include "ext3.cuh"

typedef unsigned int u32;
typedef unsigned long long u64;
__device__ constexpr uint64_t EPS_SQ = 0xFFFFFFFFULL * 0xFFFFFFFFULL;  // 2^128 mod p

// PTX reduce128 on four limbs (same as the GL_PTX_REDUCE arm).
__device__ __forceinline__ uint64_t red4(u32 l0, u32 l1, u32 x2, u32 x3) {
    u32 r0, r1;
    asm("{\n\t.reg .u32 t0, t1, m, u0, u1, c;\n\t"
        "sub.cc.u32 t0, %2, %5;\n\tsubc.cc.u32 t1, %3, 0;\n\tsubc.u32 m, 0, 0;\n\t"
        "sub.cc.u32 t0, t0, m;\n\tsubc.u32 t1, t1, 0;\n\t"
        "sub.cc.u32 u0, 0, %4;\n\tsubc.u32 u1, %4, 0;\n\t"
        "add.cc.u32 t0, t0, u0;\n\taddc.cc.u32 t1, t1, u1;\n\taddc.u32 c, 0, 0;\n\tneg.s32 m, c;\n\t"
        "add.cc.u32 %0, t0, m;\n\taddc.u32 %1, t1, 0;\n\t}"
        : "=r"(r0), "=r"(r1) : "r"(l0), "r"(l1), "r"(x2), "r"(x3));
    return ((uint64_t)r1 << 32) | r0;
}
__device__ __forceinline__ uint64_t red128p(uint64_t lo, uint64_t hi) { return red4((u32)lo, (u32)(lo >> 32), (u32)hi, (u32)(hi >> 32)); }

// overflow fold: c in {0,1,2} additions of EPS_SQ with add_no_canonicalize (C++, same as today)
__device__ __forceinline__ uint64_t fold_cpp(uint64_t r, u32 c) {
    if (c > 0) { r = goldilocks::add_no_canonicalize(r, EPS_SQ); if (c > 1) r = goldilocks::add_no_canonicalize(r, EPS_SQ); }
    return r;
}
// overflow fold, branch-free PTX: add_no_canonicalize(x, 0) == x, so two masked adds are identical.
__device__ __forceinline__ uint64_t fold_ptx(uint64_t r, u32 c) {
    u32 r0 = (u32)r, r1 = (u32)(r >> 32);
    asm("{\n\t.reg .u32 a0, a1, m, k;\n\t.reg .pred p;\n\t"
        "setp.ne.u32 p, %2, 0;\n\tselp.u32 a0, 1, 0, p;\n\tselp.u32 a1, 0xfffffffe, 0, p;\n\t"
        "add.cc.u32 %0, %0, a0;\n\taddc.cc.u32 %1, %1, a1;\n\taddc.u32 k, 0, 0;\n\tneg.s32 m, k;\n\t"
        "add.cc.u32 %0, %0, m;\n\taddc.u32 %1, %1, 0;\n\t"
        "setp.gt.u32 p, %2, 1;\n\tselp.u32 a0, 1, 0, p;\n\tselp.u32 a1, 0xfffffffe, 0, p;\n\t"
        "add.cc.u32 %0, %0, a0;\n\taddc.cc.u32 %1, %1, a1;\n\taddc.u32 k, 0, 0;\n\tneg.s32 m, k;\n\t"
        "add.cc.u32 %0, %0, m;\n\taddc.u32 %1, %1, 0;\n\t}"
        : "+r"(r0), "+r"(r1) : "r"(c));
    return ((uint64_t)r1 << 32) | r0;
}

// V1: today's dot3 with the PTX reduce only.
__device__ __forceinline__ uint64_t dot3_v1(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
    uint64_t lo0 = a0 * b0, hi0 = __umul64hi(a0, b0), lo1 = a1 * b1, hi1 = __umul64hi(a1, b1), lo2 = a2 * b2, hi2 = __umul64hi(a2, b2);
    uint64_t s01_lo = lo0 + lo1; uint64_t c01 = s01_lo < lo0; uint64_t s01_hi = hi0 + hi1 + c01; u32 o1 = s01_hi < hi0 + c01;
    uint64_t s_lo = s01_lo + lo2; uint64_t c012 = s_lo < s01_lo; uint64_t s_hi = s01_hi + hi2 + c012; u32 o2 = s_hi < hi2 + c012;
    return fold_cpp(red128p(s_lo, s_hi), o1 + o2);
}

// Experiment 1: C++ products, 5-limb add.cc/addc accumulation, PTX reduce, fold.
template <bool PF>
__device__ __forceinline__ uint64_t dot3_x1(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
    uint64_t lo0 = a0 * b0, hi0 = __umul64hi(a0, b0), lo1 = a1 * b1, hi1 = __umul64hi(a1, b1), lo2 = a2 * b2, hi2 = __umul64hi(a2, b2);
    u32 r0, r1, r2, r3, r4;
    asm("{\n\t"
        "add.cc.u32 %0, %5, %9;\n\taddc.cc.u32 %1, %6, %10;\n\taddc.cc.u32 %2, %7, %11;\n\taddc.cc.u32 %3, %8, %12;\n\taddc.u32 %4, 0, 0;\n\t"
        "add.cc.u32 %0, %0, %13;\n\taddc.cc.u32 %1, %1, %14;\n\taddc.cc.u32 %2, %2, %15;\n\taddc.cc.u32 %3, %3, %16;\n\taddc.u32 %4, %4, 0;\n\t}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4)
        : "r"((u32)lo0), "r"((u32)(lo0 >> 32)), "r"((u32)hi0), "r"((u32)(hi0 >> 32)),
          "r"((u32)lo1), "r"((u32)(lo1 >> 32)), "r"((u32)hi1), "r"((u32)(hi1 >> 32)),
          "r"((u32)lo2), "r"((u32)(lo2 >> 32)), "r"((u32)hi2), "r"((u32)(hi2 >> 32)));
    uint64_t r = red4(r0, r1, r2, r3);
    return PF ? fold_ptx(r, r4) : fold_cpp(r, r4);
}

// one 64x64 product accumulated into 5 limbs with mad.lo/hi chains (8 multiply ops)
#define MACC(a, b)                                                                                              \
    asm("{\n\t.reg .u32 x0, x1, y0, y1;\n\tmov.b64 {x0, x1}, %5;\n\tmov.b64 {y0, y1}, %6;\n\t"                   \
        "mad.lo.cc.u32 %0, x0, y0, %0;\n\tmadc.lo.cc.u32 %1, x0, y1, %1;\n\tmadc.lo.cc.u32 %2, x1, y1, %2;\n\t"   \
        "addc.cc.u32 %3, %3, 0;\n\taddc.u32 %4, %4, 0;\n\t"                                                     \
        "mad.lo.cc.u32 %1, x1, y0, %1;\n\tmadc.hi.cc.u32 %2, x0, y1, %2;\n\tmadc.hi.cc.u32 %3, x1, y1, %3;\n\t"   \
        "addc.u32 %4, %4, 0;\n\t"                                                                               \
        "mad.hi.cc.u32 %1, x0, y0, %1;\n\tmadc.hi.cc.u32 %2, x1, y0, %2;\n\taddc.cc.u32 %3, %3, 0;\n\t"          \
        "addc.u32 %4, %4, 0;\n\t}"                                                                              \
        : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4) : "l"(a), "l"(b))

// Experiment 2a: products as mad.lo/mad.hi carry chains straight into the accumulator.
template <bool PF>
__device__ __forceinline__ uint64_t dot3_x2(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
    u32 r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;
    MACC(a0, b0); MACC(a1, b1); MACC(a2, b2);
    uint64_t r = red4(r0, r1, r2, r3);
    return PF ? fold_ptx(r, r4) : fold_cpp(r, r4);
}

// one product as 4 mul.wide.u32 (IMAD.WIDE) accumulated into 5 limbs
#define WACC(a, b)                                                                                                    \
    asm("{\n\t.reg .u32 x0, x1, y0, y1, p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h;\n\t.reg .u64 q0, q1, q2, q3;\n\t"       \
        "mov.b64 {x0, x1}, %5;\n\tmov.b64 {y0, y1}, %6;\n\t"                                                            \
        "mul.wide.u32 q0, x0, y0;\n\tmul.wide.u32 q1, x0, y1;\n\tmul.wide.u32 q2, x1, y0;\n\tmul.wide.u32 q3, x1, y1;\n\t" \
        "mov.b64 {p0l, p0h}, q0;\n\tmov.b64 {p1l, p1h}, q1;\n\tmov.b64 {p2l, p2h}, q2;\n\tmov.b64 {p3l, p3h}, q3;\n\t"     \
        "add.cc.u32 %0, %0, p0l;\n\taddc.cc.u32 %1, %1, p0h;\n\taddc.cc.u32 %2, %2, p3l;\n\taddc.cc.u32 %3, %3, p3h;\n\t"  \
        "addc.u32 %4, %4, 0;\n\t"                                                                                     \
        "add.cc.u32 %1, %1, p1l;\n\taddc.cc.u32 %2, %2, p1h;\n\taddc.cc.u32 %3, %3, 0;\n\taddc.u32 %4, %4, 0;\n\t"        \
        "add.cc.u32 %1, %1, p2l;\n\taddc.cc.u32 %2, %2, p2h;\n\taddc.cc.u32 %3, %3, 0;\n\taddc.u32 %4, %4, 0;\n\t}"       \
        : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4) : "l"(a), "l"(b))

// Experiment 2b: products as 4 IMAD.WIDE each.
template <bool PF>
__device__ __forceinline__ uint64_t dot3_x3(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
    u32 r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;
    WACC(a0, b0); WACC(a1, b1); WACC(a2, b2);
    uint64_t r = red4(r0, r1, r2, r3);
    return PF ? fold_ptx(r, r4) : fold_cpp(r, r4);
}

template <int V>
__device__ __forceinline__ uint64_t D3(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
    if constexpr (V == 0) return ext3::dot3(a0, b0, a1, b1, a2, b2);
    if constexpr (V == 1) return dot3_v1(a0, b0, a1, b1, a2, b2);
    if constexpr (V == 2) return dot3_x1<false>(a0, b0, a1, b1, a2, b2);
    if constexpr (V == 3) return dot3_x1<true>(a0, b0, a1, b1, a2, b2);
    if constexpr (V == 4) return dot3_x2<false>(a0, b0, a1, b1, a2, b2);
    if constexpr (V == 5) return dot3_x2<true>(a0, b0, a1, b1, a2, b2);
    if constexpr (V == 6) return dot3_x3<false>(a0, b0, a1, b1, a2, b2);
    if constexpr (V == 7) return dot3_x3<true>(a0, b0, a1, b1, a2, b2);
    return 0;
}
constexpr int NV = 8;
const char *VN[NV] = {"today", "ptx-red", "x1 chain", "x1 chain+pf", "x2 madhi", "x2 madhi+pf", "x2b wide", "x2b wide+pf"};

using ext3::Fe3;
template <int V> __device__ __forceinline__ Fe3 M3(const Fe3 &x, const Fe3 &y) {
    uint64_t b1_2 = goldilocks::add(y.b, y.b), b2_2 = goldilocks::add(y.c, y.c);
    return ext3::make(D3<V>(x.a, y.a, x.b, b2_2, x.c, b1_2), D3<V>(x.a, y.b, x.b, y.a, x.c, b2_2), D3<V>(x.a, y.c, x.b, y.b, x.c, y.a));
}

template <int V> __global__ void kat(const uint64_t *in, uint64_t *out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t *v = in + 6 * i;
    out[4 * i] = D3<V>(v[0], v[1], v[2], v[3], v[4], v[5]);
    Fe3 r = M3<V>(ext3::make(v[0], v[1], v[2]), ext3::make(v[3], v[4], v[5]));
    out[4 * i + 1] = r.a; out[4 * i + 2] = r.b; out[4 * i + 3] = r.c;
}
template <int V> __global__ void lat(const uint64_t *in, uint64_t *out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t *v = in + 6 * i;
    Fe3 x = ext3::make(v[0], v[1], v[2]), y = ext3::make(v[3], v[4], v[5]);
#pragma unroll 4
    for (int k = 0; k < 64; k++) x = M3<V>(x, y);
    out[i] = x.a ^ x.b ^ x.c;
}
template <int V> __global__ void thr(const uint64_t *in, uint64_t *out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t *v = in + 6 * i;
    Fe3 y = ext3::make(v[3], v[4], v[5]);
    Fe3 x0 = ext3::make(v[0], v[1], v[2]), x1 = ext3::make(v[1], v[2], v[0]), x2 = ext3::make(v[2], v[0], v[1]), x3 = ext3::make(~v[0], v[1], v[2]);
#pragma unroll 2
    for (int k = 0; k < 16; k++) { x0 = M3<V>(x0, y); x1 = M3<V>(x1, y); x2 = M3<V>(x2, y); x3 = M3<V>(x3, y); }
    out[i] = x0.a ^ x1.b ^ x2.c ^ x3.a;
}
typedef void (*LF)(const uint64_t *, uint64_t *, size_t);
template <int V> void Lk(const uint64_t *a, uint64_t *b, size_t n) { kat<V><<<(n + 255) / 256, 256>>>(a, b, n); }
template <int V> void Ll(const uint64_t *a, uint64_t *b, size_t n) { lat<V><<<(n + 255) / 256, 256>>>(a, b, n); }
template <int V> void Lt(const uint64_t *a, uint64_t *b, size_t n) { thr<V><<<(n + 255) / 256, 256>>>(a, b, n); }
#define ALL(L) {L<0>, L<1>, L<2>, L<3>, L<4>, L<5>, L<6>, L<7>}
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

int main() {
    const uint64_t P = 0xFFFFFFFF00000001ULL;
    uint64_t edge[] = {0, 1, 2, 0xffffffffULL, 0x100000000ULL, P - 1, P, P + 1, ~1ULL, ~0ULL, 1ULL << 63, 0xffffffff00000000ULL};
    const size_t NE = sizeof(edge) / 8;
    size_t N = 1 << 22;
    std::vector<uint64_t> in(6 * N);
    std::mt19937_64 rng(0xd073ULL);
    size_t i = 0;
    for (; i < 200000; i++) for (int k = 0; k < 6; k++) in[6 * i + k] = edge[rng() % NE];  // edge combos incl. overflow 2
    for (; i < 400000; i++) for (int k = 0; k < 6; k++) in[6 * i + k] = ~0ULL - (rng() & 0xffff);  // high: overflow count 2
    for (; i < N; i++) for (int k = 0; k < 6; k++) in[6 * i + k] = rng();
    uint64_t *din, *dout; CK(cudaMalloc(&din, 6 * N * 8)); CK(cudaMalloc(&dout, 4 * N * 8));
    CK(cudaMemcpy(din, in.data(), 6 * N * 8, cudaMemcpyHostToDevice));
    // host oracle for the baseline dot3: exact sum mod p via __int128 then compare canonical values
    LF K[NV] = ALL(Lk), LT[NV] = ALL(Ll), TT[NV] = ALL(Lt);
    std::vector<uint64_t> ref(4 * N), got(4 * N);
    K[0](din, dout, N); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(ref.data(), dout, 4 * N * 8, cudaMemcpyDeviceToHost));
    size_t hb = 0;
    for (size_t j = 0; j < N; j++) {
        unsigned __int128 s = 0; const uint64_t *v = &in[6 * j];
        for (int k = 0; k < 3; k++) s += ((unsigned __int128)(v[2 * k] % P) * (v[2 * k + 1] % P)) % P;
        if ((uint64_t)(s % P) != ref[4 * j] % P) hb++;
    }
    printf("KAT today dot3 vs host __int128 (mod p): %zu mismatches / %zu\n", hb, N);
    int bad_total = (int)hb;
    for (int v = 1; v < NV; v++) {
        K[v](din, dout, N); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(got.data(), dout, 4 * N * 8, cudaMemcpyDeviceToHost));
        size_t bd = 0, bm = 0; for (size_t j = 0; j < N; j++) { if (got[4 * j] != ref[4 * j]) bd++; for (int k = 1; k < 4; k++) if (got[4 * j + k] != ref[4 * j + k]) bm++; }
        printf("KAT %-12s raw dot3 mismatches %zu, raw ext3 mul limb mismatches %zu (of %zu)\n", VN[v], bd, bm, N);
        bad_total += (int)(bd + bm);
    }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int w = 0; w < 2; w++) {
        LF *f = w ? TT : LT; std::vector<std::vector<float>> ms(NV);
        for (int v = 0; v < NV; v++) f[v](din, dout, N); CK(cudaDeviceSynchronize());
        for (int rep = 0; rep < 15; rep++) for (int vv = 0; vv < NV; vv++) { int v = (rep & 1) ? NV - 1 - vv : vv;
            cudaEventRecord(e0); f[v](din, dout, N); cudaEventRecord(e1); cudaEventSynchronize(e1); float t; cudaEventElapsedTime(&t, e0, e1); ms[v].push_back(t); }
        float base = 0;
        for (int v = 0; v < NV; v++) { auto s = ms[v]; std::sort(s.begin(), s.end()); float m = s[7]; if (!v) base = m;
            printf("%s %-12s median %.3f ms (min %.3f max %.3f) vs today %+.1f%%\n", w ? "THR" : "LAT", VN[v], m, s.front(), s.back(), (m / base - 1) * 100); }
    }
    printf("VERDICT: kat_total_mismatches=%d\n", bad_total);
}
