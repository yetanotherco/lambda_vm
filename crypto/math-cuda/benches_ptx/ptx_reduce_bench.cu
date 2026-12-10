// Standalone micro-benchmark + KAT for Goldilocks mul variants (measure-only).
// Build: nvcc -O3 -std=c++17 -arch sm_120 -I<kernels> -Xptxas -v ptx_reduce_bench.cu
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include "goldilocks.cuh"

using goldilocks::EPSILON;

// --- PTX reduce128 (design: sub.cc/subc borrow mask, x2*E as (-x2, x2-(x2!=0)), add.cc/addc + carry fold)
__device__ __forceinline__ uint64_t reduce128_ptx(uint64_t lo, uint64_t hi) {
    uint32_t l0 = (uint32_t)lo, l1 = (uint32_t)(lo >> 32);
    uint32_t x2 = (uint32_t)hi, x3 = (uint32_t)(hi >> 32);
    uint32_t r0, r1;
    asm("{\n\t"
        ".reg .u32 t0, t1, m, u0, u1;\n\t"
        "sub.cc.u32  t0, %2, %5;\n\t"      // lo - x3
        "subc.cc.u32 t1, %3, 0;\n\t"
        "subc.u32    m, 0, 0;\n\t"         // m = borrow ? 0xffffffff : 0
        "sub.cc.u32  t0, t0, m;\n\t"       // t0 -= EPSILON on borrow
        "subc.u32    t1, t1, 0;\n\t"
        "sub.cc.u32  u0, 0, %4;\n\t"       // x2*E low  = -x2
        "subc.u32    u1, %4, 0;\n\t"       // x2*E high = x2 - (x2 != 0)
        "add.cc.u32  t0, t0, u0;\n\t"
        "addc.cc.u32 t1, t1, u1;\n\t"
        "subc.u32    m, 0, 0;\n\t"         // NOTE: CF here is a carry; checked by KAT
        "add.cc.u32  %0, t0, m;\n\t"
        "addc.u32    %1, t1, 0;\n\t"
        "}"
        : "=r"(r0), "=r"(r1)
        : "r"(l0), "r"(l1), "r"(x2), "r"(x3));
    return ((uint64_t)r1 << 32) | r0;
}

// variant with an explicit carry -> mask (no reliance on subc-after-addc semantics)
__device__ __forceinline__ uint64_t reduce128_ptx2(uint64_t lo, uint64_t hi) {
    uint32_t l0 = (uint32_t)lo, l1 = (uint32_t)(lo >> 32);
    uint32_t x2 = (uint32_t)hi, x3 = (uint32_t)(hi >> 32);
    uint32_t r0, r1;
    asm("{\n\t"
        ".reg .u32 t0, t1, m, u0, u1, c;\n\t"
        "sub.cc.u32  t0, %2, %5;\n\t"
        "subc.cc.u32 t1, %3, 0;\n\t"
        "subc.u32    m, 0, 0;\n\t"
        "sub.cc.u32  t0, t0, m;\n\t"
        "subc.u32    t1, t1, 0;\n\t"
        "sub.cc.u32  u0, 0, %4;\n\t"
        "subc.u32    u1, %4, 0;\n\t"
        "add.cc.u32  t0, t0, u0;\n\t"
        "addc.cc.u32 t1, t1, u1;\n\t"
        "addc.u32    c, 0, 0;\n\t"
        "neg.s32     m, c;\n\t"
        "add.cc.u32  %0, t0, m;\n\t"
        "addc.u32    %1, t1, 0;\n\t"
        "}"
        : "=r"(r0), "=r"(r1)
        : "r"(l0), "r"(l1), "r"(x2), "r"(x3));
    return ((uint64_t)r1 << 32) | r0;
}

// --- 4-partial-product C++ product (no lo/hi recomputation)
__device__ __forceinline__ void prod4(uint64_t a, uint64_t b, uint64_t &lo, uint64_t &hi) {
    uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32), b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint64_t p00 = (uint64_t)a0 * b0, p01 = (uint64_t)a0 * b1, p10 = (uint64_t)a1 * b0, p11 = (uint64_t)a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    lo = (mid << 32) | (uint32_t)p00;
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// --- PTX madc product
__device__ __forceinline__ void prod_ptx(uint64_t a, uint64_t b, uint64_t &lo, uint64_t &hi) {
    uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32), b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t r0, r1, r2, r3;
    asm("{\n\t"
        "mul.lo.u32     %0, %4, %6;\n\t"
        "mul.hi.u32     %1, %4, %6;\n\t"
        "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
        "madc.hi.u32    %2, %4, %7, 0;\n\t"
        "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
        "madc.hi.u32    %3, %5, %7, 0;\n\t"
        "mad.lo.cc.u32  %2, %5, %7, %2;\n\t"
        "addc.u32       %3, %3, 0;\n\t"
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    lo = ((uint64_t)r1 << 32) | r0;
    hi = ((uint64_t)r3 << 32) | r2;
}

template <int V> __device__ __forceinline__ uint64_t gmul(uint64_t a, uint64_t b) {
    if constexpr (V == 0) return goldilocks::mul(a, b);                                  // today
    if constexpr (V == 1) return reduce128_ptx2(a * b, __umul64hi(a, b));                // PTX reduce only
    if constexpr (V == 2) { uint64_t l, h; prod4(a, b, l, h); return goldilocks::reduce128(l, h); }   // 4-product C++
    if constexpr (V == 3) { uint64_t l, h; prod_ptx(a, b, l, h); return goldilocks::reduce128(l, h); } // PTX product
    if constexpr (V == 4) { uint64_t l, h; prod_ptx(a, b, l, h); return reduce128_ptx2(l, h); }        // PTX both
    if constexpr (V == 5) return reduce128_ptx(a * b, __umul64hi(a, b));                 // PTX reduce (subc-mask fold)
    return 0;
}
constexpr int NV = 6;
const char *VNAME[NV] = {"today(C++)", "ptx-reduce", "prod4-C++", "ptx-prod", "ptx-prod+red", "ptx-reduce-b"};

template <int V> __global__ void kat_mul(const uint64_t *a, const uint64_t *b, uint64_t *c, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) c[i] = gmul<V>(a[i], b[i]);
}
template <int V> __global__ void kat_red(const uint64_t *lo, const uint64_t *hi, uint64_t *c, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    if constexpr (V == 0) c[i] = goldilocks::reduce128(lo[i], hi[i]);
    else if constexpr (V == 1) c[i] = reduce128_ptx2(lo[i], hi[i]);
    else c[i] = reduce128_ptx(lo[i], hi[i]);
}
template <int V> __global__ void lat(const uint64_t *a, const uint64_t *b, uint64_t *c, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = a[i], y = b[i];
#pragma unroll 16
    for (int k = 0; k < 128; k++) x = gmul<V>(x, y);
    c[i] = x;
}
template <int V> __global__ void thr(const uint64_t *a, const uint64_t *b, uint64_t *c, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x0 = a[i], x1 = x0 ^ 0x1234567ULL, x2 = x0 + 77, x3 = ~x0, y = b[i];
#pragma unroll 8
    for (int k = 0; k < 32; k++) { x0 = gmul<V>(x0, y); x1 = gmul<V>(x1, y); x2 = gmul<V>(x2, y); x3 = gmul<V>(x3, y); }
    c[i] = x0 ^ x1 ^ x2 ^ x3;
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

template <int V> void launch_kat(const uint64_t *a, const uint64_t *b, uint64_t *c, size_t n) { kat_mul<V><<<(n + 255) / 256, 256>>>(a, b, c, n); }
template <int V> void launch_lat(const uint64_t *a, const uint64_t *b, uint64_t *c, size_t n) { lat<V><<<(n + 255) / 256, 256>>>(a, b, c, n); }
template <int V> void launch_thr(const uint64_t *a, const uint64_t *b, uint64_t *c, size_t n) { thr<V><<<(n + 255) / 256, 256>>>(a, b, c, n); }
typedef void (*LF)(const uint64_t *, const uint64_t *, uint64_t *, size_t);

int main() {
    const uint64_t P = 0xFFFFFFFF00000001ULL;
    // ---------- KAT ----------
    std::vector<uint64_t> A, B;
    uint64_t edge[] = {0, 1, 2, 0xffffffffULL, 0x100000000ULL, P - 1, P, P + 1, 0xfffffffffffffffeULL, 0xffffffffffffffffULL,
                       0x8000000000000000ULL, 0x7fffffffffffffffULL, 0xffffffff00000000ULL, 0x00000000ffffffffULL, 0x0000000100000001ULL};
    for (uint64_t x : edge) for (uint64_t y : edge) { A.push_back(x); B.push_back(y); }
    size_t nedge = A.size();
    std::mt19937_64 rng(0x5eedULL);
    size_t N = 1 << 22;
    while (A.size() < N) { A.push_back(rng()); B.push_back(rng()); }
    // raw (lo,hi) vectors for reduce128 directly: arbitrary halves incl. x2=0, borrow/no-borrow, carry/no-carry
    std::vector<uint64_t> L, H;
    uint64_t hv[] = {0, 1, 0xffffffffULL, 0x100000000ULL, 0xffffffff00000000ULL, 0xffffffffffffffffULL, 0x00000001ffffffffULL, 0xfffffffe00000001ULL};
    for (uint64_t x : edge) for (uint64_t y : hv) { L.push_back(x); H.push_back(y); }
    while (L.size() < N) { L.push_back(rng()); uint64_t h = rng(); if (rng() % 4 == 0) h &= 0xffffffff00000000ULL; H.push_back(h); }

    uint64_t *dA, *dB, *dC, *dL, *dH;
    CK(cudaMalloc(&dA, N * 8)); CK(cudaMalloc(&dB, N * 8)); CK(cudaMalloc(&dC, N * 8)); CK(cudaMalloc(&dL, N * 8)); CK(cudaMalloc(&dH, N * 8));
    CK(cudaMemcpy(dA, A.data(), N * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), N * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dL, L.data(), N * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dH, H.data(), N * 8, cudaMemcpyHostToDevice));
    LF kats[NV] = {launch_kat<0>, launch_kat<1>, launch_kat<2>, launch_kat<3>, launch_kat<4>, launch_kat<5>};
    std::vector<uint64_t> ref(N), got(N);
    kats[0](dA, dB, dC, N); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(ref.data(), dC, N * 8, cudaMemcpyDeviceToHost));
    // host oracle for the baseline: independent __int128 reduction mirroring the CPU path
    auto hostmul = [&](uint64_t a, uint64_t b) {
        unsigned __int128 p = (unsigned __int128)a * b; uint64_t lo = (uint64_t)p, hi = (uint64_t)(p >> 64);
        uint64_t x3 = hi >> 32, x2 = hi & 0xffffffffULL;
        uint64_t t0 = lo - x3; if (lo < x3) t0 -= 0xffffffffULL;
        uint64_t t1 = (x2 << 32) - x2; uint64_t s = t0 + t1; if (s < t0) s += 0xffffffffULL; return s; };
    size_t hb = 0;
    for (size_t i = 0; i < N; i++) if (hostmul(A[i], B[i]) != ref[i]) hb++;
    printf("KAT baseline vs host __int128 oracle: %zu mismatches / %zu\n", hb, N);
    struct { uint64_t a, b, want; } vec[] = {{P, 1, P}, {1ULL << 32, 1ULL << 32, 0xffffffffULL}, {P - 1, P - 1, 0xffffffff00000002ULL},
                                             {~0ULL, ~0ULL, 0xfffffffc00000004ULL}};
    int total_bad = (int)hb;
    for (int v = 0; v < NV; v++) {
        kats[v](dA, dB, dC, N); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(got.data(), dC, N * 8, cudaMemcpyDeviceToHost));
        size_t bad = 0; for (size_t i = 0; i < N; i++) if (got[i] != ref[i]) bad++;
        // named vectors
        int vb = 0; for (auto &t : vec) { std::vector<uint64_t> a1{t.a}, b1{t.b}; uint64_t r;
            CK(cudaMemcpy(dA, &t.a, 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, &t.b, 8, cudaMemcpyHostToDevice));
            kats[v](dA, dB, dC, 1); CK(cudaMemcpy(&r, dC, 8, cudaMemcpyDeviceToHost)); if (r != t.want) { vb++; printf("  v%d vec %016llx*%016llx = %016llx want %016llx\n", v, (unsigned long long)t.a, (unsigned long long)t.b, (unsigned long long)r, (unsigned long long)t.want);} }
        CK(cudaMemcpy(dA, A.data(), N * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), N * 8, cudaMemcpyHostToDevice));
        printf("KAT mul %-14s mismatches %zu / %zu (edge pairs %zu), named-vector misses %d\n", VNAME[v], bad, N, nedge, vb);
        total_bad += (int)bad + vb;
    }
    // direct reduce128 KAT
    std::vector<uint64_t> rref(N);
    kat_red<0><<<(N + 255) / 256, 256>>>(dL, dH, dC, N); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(rref.data(), dC, N * 8, cudaMemcpyDeviceToHost));
    for (int v = 1; v <= 2; v++) {
        if (v == 1) kat_red<1><<<(N + 255) / 256, 256>>>(dL, dH, dC, N); else kat_red<2><<<(N + 255) / 256, 256>>>(dL, dH, dC, N);
        CK(cudaDeviceSynchronize()); CK(cudaMemcpy(got.data(), dC, N * 8, cudaMemcpyDeviceToHost));
        size_t bad = 0; for (size_t i = 0; i < N; i++) if (got[i] != rref[i]) bad++;
        printf("KAT reduce128 %s raw (lo,hi) mismatches %zu / %zu\n", v == 1 ? "ptx-reduce  " : "ptx-reduce-b", bad, N);
        total_bad += (int)bad;
    }
    // ---------- timing ----------
    LF lats[NV] = {launch_lat<0>, launch_lat<1>, launch_lat<2>, launch_lat<3>, launch_lat<4>, launch_lat<5>};
    LF thrs[NV] = {launch_thr<0>, launch_thr<1>, launch_thr<2>, launch_thr<3>, launch_thr<4>, launch_thr<5>};
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    size_t T = N; // 4M threads x 128 muls
    for (int which = 0; which < 2; which++) {
        LF *fs = which == 0 ? lats : thrs;
        std::vector<std::vector<float>> ms(NV);
        for (int v = 0; v < NV; v++) fs[v](dA, dB, dC, T);  // warm
        CK(cudaDeviceSynchronize());
        for (int rep = 0; rep < 15; rep++)
            for (int vv = 0; vv < NV; vv++) {
                int v = (rep & 1) ? NV - 1 - vv : vv;  // alternate order
                cudaEventRecord(e0); fs[v](dA, dB, dC, T); cudaEventRecord(e1); cudaEventSynchronize(e1);
                float t; cudaEventElapsedTime(&t, e0, e1); ms[v].push_back(t);
            }
        float base = 0;
        for (int v = 0; v < NV; v++) {
            auto s = ms[v]; std::sort(s.begin(), s.end()); float med = s[s.size() / 2];
            if (v == 0) base = med;
            double ns = med * 1e6 / (double)(T * 128);
            printf("%s %-14s median %.3f ms  min %.3f max %.3f  ns/product %.5f  vs today %+.1f%%\n", which == 0 ? "LAT" : "THR", VNAME[v], med, s.front(), s.back(), ns, (med / base - 1) * 100);
        }
    }
    printf("VERDICT: kat_total_mismatches=%d\n", total_bad);
    return 0;
}
