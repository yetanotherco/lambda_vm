// R4 FRI fold + twiddle-update kernels on device. The host orchestrator
// loops log2(N) times: sample zeta on host, fold on device, keccak leaves
// + tree on device, D2H the root, transcript-append on host, update
// twiddles on device.
//
// Layout: ext3 evaluations are stored INTERLEAVED as
// `[a0,b0,c0, a1,b1,c1, ...]`, same layout the deep-poly LDE output
// already produces. Twiddles are base-field, one u64 per entry.

#include "goldilocks.cuh"
#include "extension.cuh"

// GPU port of fold_evaluations_in_place. Port is out-of-place to avoid
// races across threads:
//   out[j] = (lo + hi) + inv_tw[j] * zeta * (lo - hi)
// where lo = evals[2j], hi = evals[2j+1]. Both lo/hi and zeta are ext3.
// inv_tw[j] is a base-field twiddle (F * E -> E).
//
// Writes N/2 ext3 outputs (EXT_DEGREE * n_out u64 total) into `out`. `in` is the
// previous layer of 2 * n_out ext3 values (6 * n_out u64 total).
extern "C" __global__ void fri_fold_ext3(
    const uint64_t *in,        // EXT_DEGREE * 2*n_out u64 (ext3 interleaved)
    uint64_t n_out,            // number of output ext3 elements (= N/2)
    const uint64_t *inv_tw,    // n_out base-field twiddles
    const uint64_t *zeta,      // 3 u64 (ext3)
    uint64_t *out) {           // EXT_DEGREE * n_out u64 (ext3 interleaved)
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_out) return;

    const uint64_t *lo_p = in + 2 * j * EXT_DEGREE;
    const uint64_t *hi_p = lo_p + EXT_DEGREE;

    extension::Fe lo = extension::load(lo_p);
    extension::Fe hi = extension::load(hi_p);
    extension::Fe sum = extension::add(lo, hi);
    extension::Fe diff = extension::sub(lo, hi);

    extension::Fe z = extension::load(zeta);
    extension::Fe zd = extension::mul(z, diff);      // ext3 * ext3 = ext3
    uint64_t tw = inv_tw[j];
    extension::Fe tzd = extension::mul_base(zd, tw); // base * ext3 = ext3 (componentwise)
    extension::Fe res = extension::add(sum, tzd);

    uint64_t *out_p = out + j * EXT_DEGREE;
    extension::store(out_p, res);
}

// update_twiddles: tw_out[j] = tw_in[2j]^2 for j in 0..n_out.
// Separate input/output buffers: thread j reads tw_in[2j] while thread 2j
// writes tw_out[2j], so an in-place version would race across threads.
extern "C" __global__ void fri_update_twiddles(
    const uint64_t *tw_in,
    uint64_t *tw_out,
    uint64_t n_out) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_out) return;
    uint64_t old = tw_in[2 * j];
    tw_out[j] = goldilocks::mul(old, old);
}

// Gather interleaved ext3 elements at arbitrary positions: one thread per
// query copies evals[positions[i]] (3 u64) into out[i]. Serves the FRI query
// phase's symmetric-eval reads off the resident layer buffers.
extern "C" __global__ void gather_ext3_at(
    const uint64_t *evals,
    const uint32_t *positions,
    uint64_t q,
    uint64_t *out
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q) return;
    uint64_t p = positions[i];
    extension::store(out + i * EXT_DEGREE, extension::load(evals + p * EXT_DEGREE));
}
