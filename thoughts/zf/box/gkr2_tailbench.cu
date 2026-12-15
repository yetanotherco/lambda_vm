// Microbench (lane gkrtail): what a small gkr2 round costs as its own launch vs as one more pass of a
// resident block (the fused or gate-kernel tail). Timing only; values are random.
// Build: nvcc -O3 -std=c++17 -arch sm_120 -DLAMBDA_VM_EXT4 -I<kernels> gkr2_tailbench.cu -o tb
#include "sumcheck.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 2) void loop_rounds(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t stride, uint64_t quarter,
    EXT_PARAMS(s), EXT_PARAMS(h), const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo,
    uint64_t *__restrict__ d_partials, unsigned int *d_ticket, uint64_t *d_slot,
    const volatile uint64_t *mailbox, int poll, int iters, int mode = 0) {
    __shared__ uint64_t seen;
    for (int i = 0; i < iters; i++) {
        if (poll) {
            // One read of a host-mapped word a round: the gate kernel's wait when the host is ready.
            if (threadIdx.x == 0) {
                uint64_t v;
                do { v = mailbox[0]; } while (v == ~0ull);
                seen = v;
            }
            __syncthreads();
        }
        if (mode == 0)
            gkr2_round_body<false, true>(p, q, stride, quarter, 1, EXT_ARGS(s), EXT_ARGS(h), e_hi, e_lo,
                                         0, 0, 0, d_partials, d_ticket, d_slot, (uint64_t)i + 1);
        else if (mode == 1)
            gkr2_round_body<false, false>(p, q, stride, quarter, 1, EXT_ARGS(s), EXT_ARGS(h), e_hi, e_lo,
                                          0, 0, 0, d_partials, d_ticket, d_slot, (uint64_t)i + 1);
        else
            slot_sums(d_partials, 4, d_ticket, d_slot, (uint64_t)i + 1);
        __syncthreads();
    }
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(2); } } while (0)

int main() {
    const uint64_t stride = 1 << 13, cells = 4 * stride;
    std::vector<uint64_t> hp(cells * EXT_DEGREE);
    for (auto &v : hp) v = ((uint64_t)rand() << 32 | rand()) % 0xffffffff00000001ull;
    uint64_t *p, *q, *eh, *el, *part, *slot, *mb_host, *mb_dev; unsigned int *ticket;
    CK(cudaMalloc(&p, hp.size() * 8)); CK(cudaMalloc(&q, hp.size() * 8));
    CK(cudaMalloc(&eh, hp.size() * 8)); CK(cudaMalloc(&el, hp.size() * 8));
    CK(cudaMemcpy(p, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(eh, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(el, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&part, 8 * 4096 * EXT_DEGREE * 8));
    CK(cudaMalloc(&ticket, 16)); CK(cudaMemset(ticket, 0, 16));
    CK(cudaHostAlloc(&slot, 1024 * 8, cudaHostAllocMapped));
    CK(cudaHostAlloc(&mb_host, 64, cudaHostAllocMapped));
    mb_host[0] = 7;
    uint64_t *slot_dev; CK(cudaHostGetDevicePointer(&slot_dev, slot, 0));
    CK(cudaHostGetDevicePointer(&mb_dev, mb_host, 0));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const uint64_t s0 = 3, s1 = 5, s2 = 7, s3 = 11;
    const int K = 2000;
    uint64_t quarters[] = {16, 64, 128, 512, 1024, 2048};
    printf("quarter grid block | launches_us/round | loop1block_us/round | loop1block+poll_us/round | loopNblk_us/round\n");
    for (uint64_t quarter : quarters) {
        uint64_t lanes = 2 * quarter;
        uint32_t block = (uint32_t)std::min<uint64_t>(std::max<uint64_t>(lanes, 32), 256);
        { uint32_t b2 = 32; while (b2 < lanes && b2 < 256) b2 <<= 1; block = b2; }
        uint32_t grid = (uint32_t)((lanes + block - 1) / block);
        uint32_t shared = std::max(4 * (block + std::max(block / 32, 1u)) * 32u, std::max(block, 256u) * 32u + 16u);
        float t_launch = 0, t_loop = 0, t_poll = 0, t_loopn = 0;
        // separate launches, as today (stream-serialized, host enqueues ahead)
        for (int rep = 0; rep < 2; rep++) {
            CK(cudaEventRecord(a, st));
            for (int i = 0; i < K; i++)
                gkr2_round_slot<<<grid, block, shared, st>>>(p, q, stride, quarter, 1, s0, s1, s2, s3, s0, s1, s2, s3, eh, el, 0, 0, 0, part, ticket, slot_dev, (uint64_t)i + 1);
            CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&t_launch, a, b));
        }
        for (int rep = 0; rep < 2; rep++) {
            CK(cudaEventRecord(a, st));
            loop_rounds<<<1, block, shared, st>>>(p, q, stride, quarter, s0, s1, s2, s3, s0, s1, s2, s3, eh, el, part, ticket, slot_dev, mb_dev, 0, K);
            CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&t_loop, a, b));
            CK(cudaEventRecord(a, st));
            loop_rounds<<<1, block, shared, st>>>(p, q, stride, quarter, s0, s1, s2, s3, s0, s1, s2, s3, eh, el, part, ticket, slot_dev, mb_dev, 1, K);
            CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&t_poll, a, b));
        }
        float t_noslot = 0, t_slotonly = 0;
        for (int rep = 0; rep < 2; rep++) {
            CK(cudaEventRecord(a, st));
            loop_rounds<<<1, block, shared, st>>>(p, q, stride, quarter, s0, s1, s2, s3, s0, s1, s2, s3, eh, el, part, ticket, slot_dev, mb_dev, 0, K, 1);
            CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&t_noslot, a, b));
            CK(cudaEventRecord(a, st));
            loop_rounds<<<1, block, shared, st>>>(p, q, stride, quarter, s0, s1, s2, s3, s0, s1, s2, s3, eh, el, part, ticket, slot_dev, mb_dev, 0, K, 2);
            CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&t_slotonly, a, b));
        }
        CK(cudaGetLastError());
        printf("%7lu %4u %5u | %8.2f | %8.2f | %8.2f | body-no-slot %8.2f | slot-only %8.2f\n", (unsigned long)quarter, grid, block,
               t_launch * 1000 / K, t_loop * 1000 / K, t_poll * 1000 / K, t_noslot * 1000 / K, t_slotonly * 1000 / K);
    }
    // one launch in isolation with a sync each (today's round trip without the host message work)
    for (uint64_t quarter : quarters) {
        uint64_t lanes = 2 * quarter; uint32_t block = 32; while (block < lanes && block < 256) block <<= 1;
        uint32_t grid = (uint32_t)((lanes + block - 1) / block);
        uint32_t shared = std::max(4 * (block + std::max(block / 32, 1u)) * 32u, std::max(block, 256u) * 32u + 16u);
        float tot = 0;
        for (int i = 0; i < 300; i++) {
            CK(cudaEventRecord(a, st));
            gkr2_round_slot<<<grid, block, shared, st>>>(p, q, stride, quarter, 1, s0, s1, s2, s3, s0, s1, s2, s3, eh, el, 0, 0, 0, part, ticket, slot_dev, (uint64_t)i + 1);
            CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            float t; CK(cudaEventElapsedTime(&t, a, b)); if (i >= 50) tot += t;
        }
        printf("isolated launch+sync quarter %lu: %.2f us (event to event)\n", (unsigned long)quarter, tot * 1000 / 250);
    }
    printf("DONE\n");
    return 0;
}
