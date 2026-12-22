// Parallel Montgomery batch inverse over ext3 elements.
//
// Algorithm: given a[0..N-1] all non-zero, compute a^{-1}[0..N-1] using
//   prefix[i]  = a[0] * a[1] * ... * a[i]    (inclusive forward scan)
//   suffix[i]  = a[i] * a[i+1] * ... * a[N-1] (inclusive backward scan)
//   total      = prefix[N-1] = suffix[0]
//   inv_total  = 1 / total                    (one Fermat inversion on host)
//   a^{-1}[i]  = prefix[i-1] * inv_total * suffix[i+1]   (boundaries use identity)
//
// Each scan is a multi-block 3-phase Hillis-Steele scan in shared memory:
//   Phase 1: each block does an inclusive scan over its 256 elements and
//            writes its block sum to a per-block totals array.
//   Phase 2: recursively scan the block totals (host re-launches this same
//            kernel set; recursion depth = ceil(log_256(N))).
//   Phase 3: each block reads its offset (the inclusive prefix of all
//            preceding block sums) and multiplies it into every element.
//
// Forward and backward kernels are mirrors of each other.
//
// Buffer layouts: all ext3 buffers are interleaved [a0,b0,c0, a1,b1,c1, ...]
// with one u64 per coordinate. `BLOCK_SIZE = 256` ext3 elements per block
// uses 6 KB of shared memory, well under the per-SM limit on Ada/Blackwell.

#include "goldilocks.cuh"
#include "extension_inv.cuh"

#define BLOCK_SIZE 256

// ---------------------------------------------------------------------------
// 1. compute_denoms_ext3
//
// `denom_sign` matches `DenomSign` on the Rust side:
//   0 (DenomSign::ZMinusX): denoms[k * n + i] = z[k] - x[i].   (R3 OOD)
//   1 (DenomSign::XMinusZ): denoms[k * n + i] = x[i] - z[k].   (R4 DEEP)
//
// Output is ext3-interleaved of length EXT_DEGREE * k_scalars * n.
//
// Launched as grid = ceil(total / BLOCK_SIZE), where total = k_scalars * n.
// Each thread builds one denom.
// ---------------------------------------------------------------------------
extern "C" __global__ void compute_denoms_ext3(
    const uint64_t *x_base,    // n u64
    const uint64_t *z_scalars, // EXT_DEGREE * k_scalars u64
    uint64_t n,
    uint64_t k_scalars,
    uint64_t denom_sign,       // 0: z - x; 1: x - z (mirrors `DenomSign`)
    uint64_t *denoms_out       // EXT_DEGREE * k_scalars * n u64
) {
    uint64_t flat = (uint64_t)blockIdx.x * BLOCK_SIZE + threadIdx.x;
    uint64_t total = k_scalars * n;
    if (flat >= total) return;

    uint64_t k = flat / n;
    uint64_t i = flat - k * n;

    // Hoist the per-thread index multiplications so the three indexed
    // loads/stores below are addition-only.
    const uint64_t *z_base = z_scalars + k * EXT_DEGREE;
    uint64_t *out_base = denoms_out + flat * EXT_DEGREE;

    uint64_t x_i = x_base[i];
    auto d = denom_sign == 0 ? extension::z_minus_x(x_i, z_base)
                             : extension::x_minus_z(x_i, z_base);
    extension::store(out_base, d);
}

// ---------------------------------------------------------------------------
// 2. block_inclusive_scan_fwd_ext3
//
// Per-block forward Hillis-Steele inclusive scan with multiplication. Writes
// scan_out[gid] = product of input[block_start..=gid] and block_totals[bid] =
// the product over the entire block.
//
// Threads handle out-of-range positions by loading the identity element (1),
// so a partial last block still produces a correct scan.
// ---------------------------------------------------------------------------
extern "C" __global__ void block_inclusive_scan_fwd_ext3(
    const uint64_t *input,  // EXT_DEGREE * n u64
    uint64_t n,
    uint64_t *scan_out,     // EXT_DEGREE * n u64
    uint64_t *block_totals  // EXT_DEGREE * K u64, K = ceil(n / BLOCK_SIZE)
) {
    __shared__ extension::Fe shmem[BLOCK_SIZE];
    uint64_t tid = threadIdx.x;
    uint64_t gid = (uint64_t)blockIdx.x * BLOCK_SIZE + tid;

    // Load input or identity. Hoist the per-thread index multiplication
    // so the three loads/stores below are addition-only.
    if (gid < n) {
        const uint64_t *in_base = input + gid * EXT_DEGREE;
        shmem[tid] = extension::load(in_base);
    } else {
        shmem[tid] = extension::one();
    }
    __syncthreads();

    // Hillis-Steele inclusive scan: 8 doubling levels for BLOCK_SIZE = 256.
    for (uint32_t offset = 1; offset < BLOCK_SIZE; offset <<= 1) {
        extension::Fe prev = (tid >= offset) ? shmem[tid - offset] : extension::one();
        __syncthreads();
        if (tid >= offset) {
            shmem[tid] = extension::mul(prev, shmem[tid]);
        }
        __syncthreads();
    }

    // Write per-element scan result.
    if (gid < n) {
        uint64_t *out_base = scan_out + gid * EXT_DEGREE;
        extension::store(out_base, shmem[tid]);
    }

    // Block total = scan value at the last VALID thread of this block.
    // The last valid gid in this block is min(block_end - 1, n - 1).
    // Computing it explicitly (instead of `tid == 255 || gid == n - 1`)
    // ensures EXACTLY ONE thread writes per block — in a partial last
    // block the two conditions would otherwise both fire and race.
    uint64_t block_end = ((uint64_t)blockIdx.x + 1) * BLOCK_SIZE;
    uint64_t last_valid_gid = (block_end - 1 < n - 1) ? (block_end - 1) : (n - 1);
    if (gid == last_valid_gid) {
        uint64_t *bt_base = block_totals + (uint64_t)blockIdx.x * EXT_DEGREE;
        extension::store(bt_base, shmem[tid]);
    }
}

// ---------------------------------------------------------------------------
// 3. apply_block_offsets_fwd_ext3
//
// Phase 3 of the forward scan: each block b > 0 multiplies its per-block
// scan by `block_totals_scanned[b-1]` (the inclusive prefix of preceding
// block totals). Block 0 has no offset, so it returns early.
// ---------------------------------------------------------------------------
extern "C" __global__ void apply_block_offsets_fwd_ext3(
    uint64_t *scan_inout,                  // EXT_DEGREE * n u64 (modified in place)
    uint64_t n,
    const uint64_t *block_totals_scanned   // EXT_DEGREE * K u64, inclusive prefix of phase-1 totals
) {
    if (blockIdx.x == 0) return;
    uint64_t tid = threadIdx.x;
    uint64_t gid = (uint64_t)blockIdx.x * BLOCK_SIZE + tid;
    if (gid >= n) return;

    const uint64_t *off_base = block_totals_scanned + (blockIdx.x - 1) * EXT_DEGREE;
    uint64_t *inout_base = scan_inout + gid * EXT_DEGREE;
    extension::Fe offset = extension::load(off_base);
    extension::Fe val = extension::load(inout_base);
    extension::Fe res = extension::mul(offset, val);
    extension::store(inout_base, res);
}

// ---------------------------------------------------------------------------
// 4. block_inclusive_scan_rev_ext3
//
// Mirror of `block_inclusive_scan_fwd_ext3` for the suffix product:
//   suffix[i] = input[i] * input[i+1] * ... * input[n-1]
//
// Block b processes pos_from_end in [b*B, (b+1)*B), where gid = n-1-pos_from_end.
// Inside shmem the order is reversed so a forward Hillis-Steele scan over
// the loaded values produces the suffix scan in the original index space.
// ---------------------------------------------------------------------------
extern "C" __global__ void block_inclusive_scan_rev_ext3(
    const uint64_t *input,
    uint64_t n,
    uint64_t *scan_out,
    uint64_t *block_totals
) {
    __shared__ extension::Fe shmem[BLOCK_SIZE];
    uint64_t tid = threadIdx.x;
    uint64_t pos_from_end = (uint64_t)blockIdx.x * BLOCK_SIZE + tid;
    bool valid = pos_from_end < n;
    uint64_t gid = valid ? (n - 1 - pos_from_end) : 0;

    if (valid) {
        const uint64_t *in_base = input + gid * EXT_DEGREE;
        shmem[tid] = extension::load(in_base);
    } else {
        shmem[tid] = extension::one();
    }
    __syncthreads();

    for (uint32_t offset = 1; offset < BLOCK_SIZE; offset <<= 1) {
        extension::Fe prev = (tid >= offset) ? shmem[tid - offset] : extension::one();
        __syncthreads();
        if (tid >= offset) {
            shmem[tid] = extension::mul(prev, shmem[tid]);
        }
        __syncthreads();
    }

    if (valid) {
        uint64_t *out_base = scan_out + gid * EXT_DEGREE;
        extension::store(out_base, shmem[tid]);
    }

    // Mutually-exclusive last-thread mask (same idea as fwd): the last
    // valid pos_from_end in this block is min(block_end - 1, n - 1).
    uint64_t block_end_rev = ((uint64_t)blockIdx.x + 1) * BLOCK_SIZE;
    uint64_t last_valid_pos = (block_end_rev - 1 < n - 1) ? (block_end_rev - 1) : (n - 1);
    if (pos_from_end == last_valid_pos) {
        uint64_t *bt_base = block_totals + (uint64_t)blockIdx.x * EXT_DEGREE;
        extension::store(bt_base, shmem[tid]);
    }
}

// ---------------------------------------------------------------------------
// 5. apply_block_offsets_rev_ext3
//
// Phase 3 of the suffix scan. Block b > 0 multiplies its per-block scan
// by the inclusive prefix of block totals from blocks [0..b-1] (which, in
// the reverse-block indexing, correspond to the indices LARGER than this
// block's gids).
// ---------------------------------------------------------------------------
extern "C" __global__ void apply_block_offsets_rev_ext3(
    uint64_t *scan_inout,
    uint64_t n,
    const uint64_t *block_totals_scanned
) {
    if (blockIdx.x == 0) return;
    uint64_t tid = threadIdx.x;
    uint64_t pos_from_end = (uint64_t)blockIdx.x * BLOCK_SIZE + tid;
    if (pos_from_end >= n) return;
    uint64_t gid = n - 1 - pos_from_end;

    const uint64_t *off_base = block_totals_scanned + (blockIdx.x - 1) * EXT_DEGREE;
    uint64_t *inout_base = scan_inout + gid * EXT_DEGREE;
    extension::Fe offset = extension::load(off_base);
    extension::Fe val = extension::load(inout_base);
    extension::Fe res = extension::mul(offset, val);
    extension::store(inout_base, res);
}

// ---------------------------------------------------------------------------
// 6. batch_inverse_combine_ext3
//
//   out[i] = prefix[i-1] * inv_total * suffix[i+1]
//
// Boundaries: prefix[-1] = identity, suffix[n] = identity.
// inv_total = 1 / (prefix[n-1]) = 1 / (suffix[0]); the caller computes it
// on host via Fermat's little theorem (one extension-field inverse per
// batch) and uploads as a EXT_DEGREE * u64 device buffer.
// ---------------------------------------------------------------------------
extern "C" __global__ void batch_inverse_combine_ext3(
    const uint64_t *prefix,      // EXT_DEGREE * n u64
    const uint64_t *suffix,      // EXT_DEGREE * n u64
    const uint64_t *inv_total,   // 3 u64
    uint64_t n,
    uint64_t *out                // EXT_DEGREE * n u64
) {
    uint64_t i = (uint64_t)blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i >= n) return;

    extension::Fe inv_t = extension::load(inv_total);

    extension::Fe p;
    if (i == 0) {
        p = extension::one();
    } else {
        const uint64_t *p_base = prefix + (i - 1) * EXT_DEGREE;
        p = extension::load(p_base);
    }

    extension::Fe s;
    if (i == n - 1) {
        s = extension::one();
    } else {
        const uint64_t *s_base = suffix + (i + 1) * EXT_DEGREE;
        s = extension::load(s_base);
    }

    extension::Fe tmp = extension::mul(p, inv_t);
    extension::Fe res = extension::mul(tmp, s);

    uint64_t *out_base = out + i * EXT_DEGREE;
    extension::store(out_base, res);
}

// ---------------------------------------------------------------------------
// 7. invert_total_ext3
//
// Invert the scan total on device so the batch stays stream-ordered.
extern "C" __global__ void invert_total_ext3(const uint64_t *src, uint64_t n, uint64_t *out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    auto value = extension::load(src + (n - 1) * EXT_DEGREE);
    extension::store(out, extension::invert(value));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 8. invert_denoms_rowwise_ext3_k<K>
//
// The same output as `compute_denoms_ext3` followed by the six-kernel batch
// inverse — `inv_out[(k * n + i) * EXT_DEGREE ..]` = 1 / (sign-dependent `x[i]`, `z[k]`
// denominator), `DenomSign` as in (1) — in ONE pass: thread `i` builds row
// `i`'s K denominators and inverts them in registers with one base-field
// inversion (`ext3_inv.cuh`). No prefix/suffix scratch, no recursion over block
// totals, no host-side or one-thread Fermat step.
//
// `zero_flag` (nullable) is set when a row's denominator product is zero, so a
// debug caller can keep the scan path's invertibility guard.
// ---------------------------------------------------------------------------
template <int K>
__device__ __forceinline__ void invert_denoms_rowwise_body(const uint64_t *__restrict__ x_base,
                                                           const uint64_t *__restrict__ z_scalars,
                                                           uint64_t n, uint64_t denom_sign,
                                                           uint64_t *__restrict__ inv_out,
                                                           uint32_t *zero_flag) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = x_base[i];
    extension::Fe d[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        d[k] = denom_sign == 0 ? extension::z_minus_x(x, z_scalars + EXT_DEGREE * k)
                               : extension::x_minus_z(x, z_scalars + EXT_DEGREE * k);
    }
    uint64_t product = extension::batch_inv<K>(d);
    if (zero_flag != nullptr && goldilocks::canonical(product) == 0) atomicOr(zero_flag, 1u);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        uint64_t *out = inv_out + ((uint64_t)k * n + i) * EXT_DEGREE;
        extension::store(out, d[k]);
    }
}

#define INVERT_DENOMS_ROWWISE(K)                                                                  \
    extern "C" __global__ void invert_denoms_rowwise_ext3_k##K(                                   \
        const uint64_t *__restrict__ x_base, const uint64_t *__restrict__ z_scalars, uint64_t n,  \
        uint64_t denom_sign, uint64_t *__restrict__ inv_out, uint32_t *zero_flag) {               \
        invert_denoms_rowwise_body<K>(x_base, z_scalars, n, denom_sign, inv_out, zero_flag);      \
    }

// K up to the barycentric multi kernels' cap (BARY_MAX_EVAL_POINTS = 8) covers
// every R3 shape; R4 asks for 1 + num_eval_points.
INVERT_DENOMS_ROWWISE(1)
INVERT_DENOMS_ROWWISE(2)
INVERT_DENOMS_ROWWISE(3)
INVERT_DENOMS_ROWWISE(4)
INVERT_DENOMS_ROWWISE(5)
INVERT_DENOMS_ROWWISE(6)
INVERT_DENOMS_ROWWISE(7)
INVERT_DENOMS_ROWWISE(8)
