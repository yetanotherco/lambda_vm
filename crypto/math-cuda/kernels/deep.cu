// R4 deep composition polynomial evaluations.
//
// For each row i in 0..domain_size, accumulate:
//   result_i = sum over j of gamma_j * (H_j(x_i) - H_j(z^K)) * inv_h[i]               (H terms)
//            + sum over j,k of gamma'_{j,k} * (t_j(x_i) - t_j(z*w^k)) * inv_t[k,i]    (trace)
//
// The kernel reads LDE column data at `i * row_stride`. Real R4 callers
// always pass `row_stride = 1` and `domain_size = lde_size` (evaluates
// every row); the stride parameter is exercised by the parity tests in
// `tests/deep.rs` so the kernel can also run a trace-coset evaluation.
// `j` ranges over num_parts for H-terms and num_total_cols (= num_main +
// num_aux) for trace terms. `k` ranges over num_eval_points.
//
// Buffer layouts (ALL on device):
//   main_lde    base, column-major: main_lde[c * lde_stride + r]
//   aux_lde     ext3 de-interleaved: aux_lde[(c*EXT_DEGREE + k) * lde_stride + r]
//   h_lde       ext3 de-interleaved: h_lde[(p*EXT_DEGREE + k) * lde_stride + r]
//   h_ood       num_parts * EXT_DEGREE  (ext3 interleaved)
//   trace_ood   num_total_cols * num_eval_points * EXT_DEGREE (ext3 interleaved,
//               indexed as (col_idx * num_eval_points + k) * EXT_DEGREE + comp)
//   gammas_h    num_parts * EXT_DEGREE
//   gammas_tr   num_total_cols * num_eval_points * EXT_DEGREE
//   inv_h       domain_size * EXT_DEGREE
//   inv_t       num_eval_points * domain_size * EXT_DEGREE
//   deep_out    domain_size * EXT_DEGREE (ext3 interleaved; caller reinterprets)

#include "goldilocks.cuh"
#include "extension.cuh"

extern "C" __global__ void deep_composition_ext3_row(
    const uint64_t *main_lde,
    const uint64_t *aux_lde,
    const uint64_t *h_lde,
    uint64_t lde_stride,
    uint64_t num_main,
    uint64_t num_aux,
    uint64_t num_parts,
    uint64_t num_eval_points,
    uint64_t row_stride,
    uint64_t domain_size,
    const uint64_t *h_ood,
    const uint64_t *trace_ood,
    const uint64_t *gammas_h,
    const uint64_t *gammas_tr,
    const uint64_t *inv_h,
    const uint64_t *inv_t,
    uint64_t *deep_out) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= domain_size) return;
    uint64_t row = i * row_stride;

    extension::Fe result = extension::zero();
    extension::Fe inv_h_i = extension::load(inv_h + i * EXT_DEGREE);

    // H-terms
    for (uint64_t j = 0; j < num_parts; ++j) {
        extension::Fe h_val = extension::load(h_lde + j * EXT_DEGREE * lde_stride + row, lde_stride);
        extension::Fe h_ood_j = extension::load(h_ood + j * EXT_DEGREE);
        extension::Fe num = extension::sub(h_val, h_ood_j);
        extension::Fe gamma = extension::load(gammas_h + j * EXT_DEGREE);
        extension::Fe tmp = extension::mul(gamma, num);
        tmp = extension::mul(tmp, inv_h_i);
        result = extension::add(result, tmp);
    }

    // Main trace terms: t_val (base) - t_ood (ext3)
    for (uint64_t j = 0; j < num_main; ++j) {
        uint64_t t_val = main_lde[j * lde_stride + row];
        for (uint64_t k = 0; k < num_eval_points; ++k) {
            uint64_t idx = (j * num_eval_points + k) * EXT_DEGREE;
            extension::Fe t_ood = extension::load(trace_ood + idx);
            extension::Fe num = extension::sub(extension::from_base(t_val), t_ood);
            extension::Fe gamma = extension::load(gammas_tr + idx);
            uint64_t inv_t_idx = (k * domain_size + i) * EXT_DEGREE;
            extension::Fe inv_t_ki = extension::load(inv_t + inv_t_idx);
            extension::Fe tmp = extension::mul(gamma, num);
            tmp = extension::mul(tmp, inv_t_ki);
            result = extension::add(result, tmp);
        }
    }

    // Aux trace terms: t_val (ext3) - t_ood (ext3)
    for (uint64_t j = 0; j < num_aux; ++j) {
        extension::Fe t_val = extension::load(aux_lde + j * EXT_DEGREE * lde_stride + row, lde_stride);
        uint64_t trace_j = num_main + j;
        for (uint64_t k = 0; k < num_eval_points; ++k) {
            uint64_t idx = (trace_j * num_eval_points + k) * EXT_DEGREE;
            extension::Fe t_ood = extension::load(trace_ood + idx);
            extension::Fe num = extension::sub(t_val, t_ood);
            extension::Fe gamma = extension::load(gammas_tr + idx);
            uint64_t inv_t_idx = (k * domain_size + i) * EXT_DEGREE;
            extension::Fe inv_t_ki = extension::load(inv_t + inv_t_idx);
            extension::Fe tmp = extension::mul(gamma, num);
            tmp = extension::mul(tmp, inv_t_ki);
            result = extension::add(result, tmp);
        }
    }

    uint64_t out_idx = i * EXT_DEGREE;
    extension::store(deep_out + out_idx, result);
}

// Out-of-place bit-reverse permutation of an interleaved ext3 codeword:
// out[i] = in[bitrev_log_n(i)]. Puts the DEEP codeword in FRI order without
// leaving the device.
extern "C" __global__ void bit_reverse_ext3_interleaved(
    const uint64_t *__restrict__ in,
    uint64_t *__restrict__ out,
    uint64_t n,
    uint32_t log_n) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t j = __brevll(i) >> (64 - log_n);
        extension::store(out + i * EXT_DEGREE, extension::load(in + j * EXT_DEGREE));
    }
}

// ---------------------------------------------------------------------------
// `deep_composition_ext3_row` with its denominators inverted in registers, per
// row, instead of read from the `inv_h` / `inv_t` buffers the six-kernel scan
// fills, and the row-independent part taken out of the row.
//
// Row `i` sits at the domain point `coset_points[i]`; its M = 1 + num_eval_points
// denominators are `x - z_scalars[m]` (DenomSign::XMinusZ: m = 0 is the H-term
// pole z^K, m = 1 + k the trace pole z·w^k — the layout the scan path's
// `compute_and_invert_denoms_ext3_dev` is called with). They are inverted
// together with ONE base-field inversion (`ext3_inv.cuh`). The inverses are the
// scan's as field elements.
//
// For each pole k,
//   Σ_j γ_jk·(t_j(x) − o_jk) = Σ_j γ_jk·t_j(x) − C_k,   C_k = Σ_j γ_jk·o_jk,
// and the H-terms alike (C_h = Σ_j γ_j·h_ood_j): a row costs one ext3×base
// product per (main column, pole), one ext3×ext3 per (aux column, pole) and per
// part, and 1 + K multiplies by the inverses. `consts` holds C_h, then
// C_0 … C_{K−1} (ext3 interleaved), computed once on the host
// (`deep::hoisted_constants`). The sum is `deep_composition_ext3_row`'s as a field
// element, written canonical.
//
// M is a template parameter so the inverses stay in registers; the host picks
// the instantiation and keeps the buffered kernel for any other M. Every row is
// read at stride 1. `zero_flag` (nullable) as in `invert_denoms_rowwise_ext3_k*`.
// ---------------------------------------------------------------------------
#include "extension_inv.cuh"

template <int M>
__device__ __forceinline__ void deep_hoisted_body(
    const uint64_t *__restrict__ main_lde, const uint64_t *__restrict__ aux_lde,
    const uint64_t *__restrict__ h_lde, uint64_t lde_stride, uint64_t num_main, uint64_t num_aux,
    uint64_t num_parts, uint64_t domain_size, const uint64_t *__restrict__ consts,
    const uint64_t *__restrict__ gammas_h, const uint64_t *__restrict__ gammas_tr,
    const uint64_t *__restrict__ coset_points, const uint64_t *__restrict__ z_scalars,
    uint64_t *__restrict__ deep_out, uint32_t *zero_flag) {
    constexpr int K = M - 1;
    constexpr int KA = K > 0 ? K : 1;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= domain_size) return;

    uint64_t x = coset_points[i];
    extension::Fe inv[M];
#pragma unroll
    for (int m = 0; m < M; ++m) inv[m] = extension::x_minus_z(x, z_scalars + EXT_DEGREE * m);
    uint64_t product = extension::batch_inv<M>(inv);
    if (zero_flag != nullptr && goldilocks::canonical(product) == 0) atomicOr(zero_flag, 1u);

    extension::Fe acc_h = extension::zero();
    for (uint64_t j = 0; j < num_parts; ++j) {
        extension::Fe h_val = extension::load(h_lde + j * EXT_DEGREE * lde_stride + i, lde_stride);
        extension::Fe gamma = extension::load(gammas_h + j * EXT_DEGREE);
        acc_h = extension::add(acc_h, extension::mul(gamma, h_val));
    }

    extension::Fe acc[KA];
#pragma unroll
    for (int k = 0; k < KA; ++k) acc[k] = extension::zero();
    for (uint64_t j = 0; j < num_main; ++j) {
        uint64_t t_val = main_lde[j * lde_stride + i];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            uint64_t idx = (j * K + k) * EXT_DEGREE;
            extension::Fe gamma = extension::load(gammas_tr + idx);
            acc[k] = extension::add(acc[k], extension::mul_base(gamma, t_val));
        }
    }
    for (uint64_t j = 0; j < num_aux; ++j) {
        extension::Fe t_val = extension::load(aux_lde + j * EXT_DEGREE * lde_stride + i, lde_stride);
        uint64_t trace_j = num_main + j;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            uint64_t idx = (trace_j * K + k) * EXT_DEGREE;
            extension::Fe gamma = extension::load(gammas_tr + idx);
            acc[k] = extension::add(acc[k], extension::mul(gamma, t_val));
        }
    }

    extension::Fe c_h = extension::load(consts);
    extension::Fe result = extension::mul(extension::sub(acc_h, c_h), inv[0]);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        extension::Fe c_k = extension::load(consts + (k + 1) * EXT_DEGREE);
        result = extension::add(result, extension::mul(extension::sub(acc[k], c_k), inv[1 + k]));
    }
    result = extension::canonical(result);
    extension::store(deep_out + i * EXT_DEGREE, result);
}

#define DEEP_HOISTED(M)                                                                           \
    extern "C" __global__ void deep_composition_ext3_hoisted_m##M(                                \
        const uint64_t *__restrict__ main_lde, const uint64_t *__restrict__ aux_lde,              \
        const uint64_t *__restrict__ h_lde, uint64_t lde_stride, uint64_t num_main,               \
        uint64_t num_aux, uint64_t num_parts, uint64_t domain_size,                               \
        const uint64_t *__restrict__ consts, const uint64_t *__restrict__ gammas_h,               \
        const uint64_t *__restrict__ gammas_tr, const uint64_t *__restrict__ coset_points,        \
        const uint64_t *__restrict__ z_scalars, uint64_t *__restrict__ deep_out,                  \
        uint32_t *zero_flag) {                                                                    \
        deep_hoisted_body<M>(main_lde, aux_lde, h_lde, lde_stride, num_main, num_aux, num_parts,  \
                             domain_size, consts, gammas_h, gammas_tr, coset_points, z_scalars,   \
                             deep_out, zero_flag);                                                \
    }

DEEP_HOISTED(1)
DEEP_HOISTED(2)
DEEP_HOISTED(3)
DEEP_HOISTED(4)
