// Folding a WHIR codeword on device.
//
// One fold halves the codeword, pairing `j` with `j + half` — the two points
// `x` and `−x`, which is half a period apart on a multiplicative domain:
//
//   out[j] = two_inv·(a + b) + (two_inv·g^{-j})·(a − b)·alpha
//
// where `a = in[j]`, `b = in[j + half]`. A transliteration of `fold_codeword`
// in `crypto/multilinear/src/whir.rs`, and `tests/whir_fold.rs` pins it there.
//
// `g^{-j}` is computed per thread by squaring rather than read from a table:
// the fold is bound by the codeword it streams, and a table would be another
// pass over memory the exponentiation does not need.
//
// Two entry points: the first fold of a chain reads the committed base-field
// codeword and lifts it, every later one is ext3 throughout. Ext3 values are
// interleaved (`[a0,b0,c0, a1,b1,c1, ...]`), the layout the rest of the crate
// uses.

#include "goldilocks.cuh"
#include "ext3.cuh"

using ext3::Fe3;

__device__ __forceinline__ uint64_t pow_base(uint64_t base, uint64_t exp) {
    uint64_t acc = 1;
    uint64_t square = base;
    while (exp > 0) {
        if (exp & 1ull) {
            acc = goldilocks::mul(acc, square);
        }
        square = goldilocks::mul(square, square);
        exp >>= 1;
    }
    return acc;
}

extern "C" __global__ void whir_fold_base_ext3(const uint64_t *__restrict__ in, uint64_t half,
                                               uint64_t two_inv, uint64_t g_inv,
                                               const uint64_t *__restrict__ alpha,
                                               uint64_t *__restrict__ out) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;

    uint64_t a = in[j];
    uint64_t b = in[j + half];
    uint64_t even = goldilocks::mul(two_inv, goldilocks::add(a, b));
    uint64_t scale = goldilocks::mul(two_inv, pow_base(g_inv, j));
    uint64_t odd = goldilocks::mul(scale, goldilocks::sub(a, b));

    // `odd·alpha` with `odd` in the base field, then `even +` it: the two
    // mixed-field shortcuts the tower gives, both bit-identical to the full
    // ext3 ops on the embedded operand.
    Fe3 term = ext3::mul_base(ext3::make(alpha[0], alpha[1], alpha[2]), odd);
    uint64_t *at = out + j * 3;
    at[0] = goldilocks::add(even, term.a);
    at[1] = term.b;
    at[2] = term.c;
}

extern "C" __global__ void whir_fold_ext3(const uint64_t *__restrict__ in, uint64_t half,
                                          uint64_t two_inv, uint64_t g_inv,
                                          const uint64_t *__restrict__ alpha,
                                          uint64_t *__restrict__ out) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;

    const uint64_t *lo = in + j * 3;
    const uint64_t *hi = in + (j + half) * 3;
    Fe3 a = ext3::make(lo[0], lo[1], lo[2]);
    Fe3 b = ext3::make(hi[0], hi[1], hi[2]);
    Fe3 even = ext3::mul_base(ext3::add(a, b), two_inv);
    uint64_t scale = goldilocks::mul(two_inv, pow_base(g_inv, j));
    Fe3 odd = ext3::mul_base(ext3::sub(a, b), scale);
    Fe3 res = ext3::add(even, ext3::mul(odd, ext3::make(alpha[0], alpha[1], alpha[2])));

    uint64_t *at = out + j * 3;
    at[0] = res.a;
    at[1] = res.b;
    at[2] = res.c;
}

// The fold blocks a round's queries open, gathered into one buffer:
// `out[(q*block + t)*limbs ..]` is `codeword[(index[q] + t*num_leaves)*limbs]`.
// One launch and one copy back, against one of each per value.
extern "C" __global__ void gather_cosets(const uint64_t *__restrict__ codeword,
                                         const uint64_t *__restrict__ indices, uint64_t queries,
                                         uint64_t num_leaves, uint64_t block, uint64_t limbs,
                                         uint64_t *__restrict__ out) {
    uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= queries * block) return;
    uint64_t q = task / block;
    uint64_t t = task - q * block;
    const uint64_t *from = codeword + (indices[q] + t * num_leaves) * limbs;
    uint64_t *at = out + task * limbs;
    for (uint64_t k = 0; k < limbs; ++k) {
        at[k] = from[k];
    }
}

// The same gather into the strided layout the coset leaf kernels read: leaf `i`
// of the `leaves` gathered (`indices[i]`) at slot `t` goes to
// `out[(i + t*leaves)*limbs ..]`, so the coset leaf kernels (`keccak256_leaves_*_coset`)
// over `out` with `num_leaves = leaves` hash exactly the committed leaves. What a
// retired tree's queried blocks are re-hashed from, on the card.
extern "C" __global__ void gather_cosets_strided(const uint64_t *__restrict__ codeword,
                                                 const uint64_t *__restrict__ indices,
                                                 uint64_t leaves, uint64_t num_leaves,
                                                 uint64_t block, uint64_t limbs,
                                                 uint64_t *__restrict__ out) {
    uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= leaves * block) return;
    uint64_t i = task / block;
    uint64_t t = task - i * block;
    const uint64_t *from = codeword + (indices[i] + t * num_leaves) * limbs;
    uint64_t *at = out + (i + t * leaves) * limbs;
    for (uint64_t k = 0; k < limbs; ++k) {
        at[k] = from[k];
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// EVERY LEVEL OF A ROUND'S FOLD IN ONE PASS.
//
// Folding `k` levels one launch at a time writes every intermediate codeword:
// the first level alone is `2^(n+1)` extension values — 1.5× the committed
// base codeword — and it is live beside the second level's (0.75×) while the
// committed codeword still is. But output `j` depends only on the strided
// coset `{j + t·n_out : t < 2^k}` (`n_out = N / 2^k`), so one thread folds its
// coset to the end in registers and the only thing written is the output.
//
// Inside a coset, level `L` pairs `(t, t + 2^(k−1−L))` — the TOP bit of that
// level's index — so the coset is a binary tree over its index bits from the
// top down. The thread walks the leaf pairs in bit-reversed order, which makes
// the two halves of every later pair adjacent in the walk, and merges them on a
// stack holding one pending value per level (a binary counter): `k` extension
// values of state rather than `2^(k−1)`.
//
// ★ RAW-IDENTICAL, not merely equal. A proof serializes raw limbs, which may be
// non-canonical, so every pair is folded with the exact operation sequence of
// `whir_fold_base_ext3` / `whir_fold_ext3` above — including `pow_base`'s
// square-and-multiply for `g^{-pos}`, replayed from a table of the same squares
// in the same ascending-bit order — on the same raw inputs. The output is the
// level-by-level result bit for bit (`tests/whir_fold.rs`,
// `tests/host_kat/whir_host_kat.cpp`).
// ─────────────────────────────────────────────────────────────────────────────

#define WHIR_MAX_FOLD 6
// Positions stay below 2^32: a codeword longer than that is refused on the host
// (`commit_from`), so 32 squares cover every exponent `pow_base` could see.
#define WHIR_POW_BITS 32

__device__ __forceinline__ uint32_t whir_reverse_low_bits(uint32_t x, uint32_t bits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < bits; ++i) {
        r = (r << 1) | ((x >> i) & 1u);
    }
    return r;
}

// `pow_base(base, exp)` from the squares `pow_base` would compute, in the order
// it would multiply them: bit for bit its result.
__device__ __forceinline__ uint64_t whir_pow_from_squares(const uint64_t *squares, uint64_t exp) {
    uint64_t acc = 1;
    uint32_t i = 0;
    while (exp > 0) {
        if (exp & 1ull) {
            acc = goldilocks::mul(acc, squares[i]);
        }
        exp >>= 1;
        ++i;
    }
    return acc;
}

// `whir_fold_base_ext3`'s arithmetic for one pair, `x_pow = g^{-pos}`.
__device__ __forceinline__ Fe3 whir_fold_pair_base(uint64_t a, uint64_t b, uint64_t two_inv,
                                                   uint64_t x_pow, const Fe3 &alpha) {
    uint64_t even = goldilocks::mul(two_inv, goldilocks::add(a, b));
    uint64_t scale = goldilocks::mul(two_inv, x_pow);
    uint64_t odd = goldilocks::mul(scale, goldilocks::sub(a, b));
    Fe3 term = ext3::mul_base(alpha, odd);
    return ext3::make(goldilocks::add(even, term.a), term.b, term.c);
}

// `whir_fold_ext3`'s arithmetic for one pair.
__device__ __forceinline__ Fe3 whir_fold_pair_ext3(const Fe3 &a, const Fe3 &b, uint64_t two_inv,
                                                   uint64_t x_pow, const Fe3 &alpha) {
    Fe3 even = ext3::mul_base(ext3::add(a, b), two_inv);
    uint64_t scale = goldilocks::mul(two_inv, x_pow);
    Fe3 odd = ext3::mul_base(ext3::sub(a, b), scale);
    return ext3::add(even, ext3::mul(odd, alpha));
}

// The squares `pow_base(g_inv, ·)` walks for level `level`'s inverse
// generator: `squares[level·WHIR_POW_BITS + i] = g_inv^(2^i)`, each the square
// of the one before, exactly as `pow_base` computes them.
__device__ __forceinline__ void whir_fold_squares(uint64_t *squares, uint32_t level,
                                                  uint64_t g_inv) {
    uint64_t square = g_inv;
    for (uint32_t i = 0; i < WHIR_POW_BITS; ++i) {
        squares[level * WHIR_POW_BITS + i] = square;
        square = goldilocks::mul(square, square);
    }
}

// Output `j` of a `k`-level fold of `in` (`n_out · 2^k` values, base-field when
// `base`), level `L` at challenge `alphas[3L..3L+3]` and at the inverse
// generator whose squares are `squares[L·WHIR_POW_BITS ..]`.
__device__ Fe3 whir_fold_coset(const uint64_t *__restrict__ in, bool base, uint64_t j,
                               uint64_t n_out, uint32_t k, uint64_t two_inv,
                               const uint64_t *squares, const uint64_t *__restrict__ alphas) {
    Fe3 pending[WHIR_MAX_FOLD];
    const uint32_t leaf_half = 1u << (k - 1);
    Fe3 v = ext3::zero();
    for (uint32_t m = 0; m < leaf_half; ++m) {
        // Level 0: the pair `(t0, t0 + 2^(k−1))` of the coset.
        uint32_t t0 = whir_reverse_low_bits(m, k - 1);
        uint64_t lo = j + (uint64_t)t0 * n_out;
        uint64_t hi = j + (uint64_t)(t0 + leaf_half) * n_out;
        uint64_t x_pow = whir_pow_from_squares(squares, lo);
        Fe3 alpha0 = ext3::make(alphas[0], alphas[1], alphas[2]);
        if (base) {
            v = whir_fold_pair_base(in[lo], in[hi], two_inv, x_pow, alpha0);
        } else {
            v = whir_fold_pair_ext3(ext3::make(in[lo * 3], in[lo * 3 + 1], in[lo * 3 + 2]),
                                    ext3::make(in[hi * 3], in[hi * 3 + 1], in[hi * 3 + 2]),
                                    two_inv, x_pow, alpha0);
        }
        // Merge up while `v` is the right half of a pair whose left is pending:
        // at level `L` the left half is level-(L−1) node `2·(m >> L)` in walk
        // order, whose index in that level's array is its bit reversal.
        uint32_t level = 1;
        uint32_t counter = m;
        while (level < k && (counter & 1u)) {
            uint32_t t_left = whir_reverse_low_bits(2u * (m >> level), k - level);
            uint64_t pos = j + (uint64_t)t_left * n_out;
            uint64_t xl = whir_pow_from_squares(squares + level * WHIR_POW_BITS, pos);
            Fe3 alpha = ext3::make(alphas[3 * level], alphas[3 * level + 1], alphas[3 * level + 2]);
            v = whir_fold_pair_ext3(pending[level], v, two_inv, xl, alpha);
            counter >>= 1;
            ++level;
        }
        if (level < k) {
            pending[level] = v;
        }
    }
    return v;
}

// The squares are the same for every thread, so a block builds them once in
// shared memory — one thread per level — before any thread folds.
__device__ __forceinline__ void whir_fold_k_kernel(const uint64_t *__restrict__ in, bool base,
                                                   uint64_t n_out, uint32_t k, uint64_t two_inv,
                                                   const uint64_t *__restrict__ g_invs,
                                                   const uint64_t *__restrict__ alphas,
                                                   uint64_t *__restrict__ out) {
    __shared__ uint64_t squares[WHIR_MAX_FOLD * WHIR_POW_BITS];
    if (threadIdx.x < k) {
        whir_fold_squares(squares, threadIdx.x, g_invs[threadIdx.x]);
    }
    __syncthreads();
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_out) return;
    Fe3 v = whir_fold_coset(in, base, j, n_out, k, two_inv, squares, alphas);
    out[j * 3] = v.a;
    out[j * 3 + 1] = v.b;
    out[j * 3 + 2] = v.c;
}

extern "C" __global__ void whir_fold_k_base_ext3(const uint64_t *__restrict__ in, uint64_t n_out,
                                                 uint32_t k, uint64_t two_inv,
                                                 const uint64_t *__restrict__ g_invs,
                                                 const uint64_t *__restrict__ alphas,
                                                 uint64_t *__restrict__ out) {
    whir_fold_k_kernel(in, true, n_out, k, two_inv, g_invs, alphas, out);
}

extern "C" __global__ void whir_fold_k_ext3(const uint64_t *__restrict__ in, uint64_t n_out,
                                            uint32_t k, uint64_t two_inv,
                                            const uint64_t *__restrict__ g_invs,
                                            const uint64_t *__restrict__ alphas,
                                            uint64_t *__restrict__ out) {
    whir_fold_k_kernel(in, false, n_out, k, two_inv, g_invs, alphas, out);
}

// ─────────────────────────────────────────────────────────────────────────────
// A WHIR CHAIN'S FIRST ROUNDS OVER ITS FACTORS IN SHARE FORM.
//
// The opening's factors are the weight `w` and the message `f`, each `2^n`
// extension values once materialised — 1.5× the committed base codeword
// together — and the first group of rounds reads them at full width before
// binding anything. They need not exist at that width:
//
//   f(x) = the column holding `x`, at its row;
//   w(x) = scale_c · eq(z_c, row)   for the column `c` holding `x`, else 0,
//
// where a column is a SHARE: a stack offset, its data, its point and its scale.
// Rounds bind the index's top bits first (`Mle::fix_first_variable` pairs `j`
// with `j + half`), so after `s − 1` of them the factors at `(bit s, rest)` are
// `Σ_p eq(α_{<s}, p) · factor(p ‖ bit s ‖ rest)` over the `2^(s−1)` bound
// prefixes `p` — computed here from the shares, per round, and summed into the
// round's evaluations. The factors are materialised only once the group's
// variables are bound (`whir_lean_materialize`), at `2^(n − bound)`.
//
// ★ EQUAL, not raw-identical: the evaluations and the bound tables are the
// values the materialised path computes, by a different sequence of the same
// field operations. Their raw limbs agree whenever both are canonical — every
// value but one in ~2^32 — which is the parity the device already has with the
// host path. The transcript absorbs canonical bytes either way.
//
// A share row is nine u64: stack offset, data offset, `lo_bits`, the offsets of
// its `eq` tables' high and low halves in `eqbuf` (in extension elements), and
// its scale (three limbs), then one spare. `eq(z, row) = hi[row >> lo_bits] ·
// lo[row & (2^lo_bits − 1)]`: the two halves of the point's table, each a few
// kilobytes, instead of the table.
// ─────────────────────────────────────────────────────────────────────────────

#define WHIR_LEAN_NONE 0xFFFFu
#define WHIR_LEAN_SHARE_WORDS 9
#define WHIR_LEAN_MAX_T 4

// The share holding each stack position, by binary search over the shares'
// offsets (sorted, disjoint): `NONE` for a position no column covers.
extern "C" __global__ void whir_lean_colmap(uint16_t *__restrict__ colmap, uint64_t len,
                                            const uint64_t *__restrict__ starts,
                                            const uint64_t *__restrict__ ends, uint32_t count) {
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; x < len; x += stride) {
        uint32_t lo = 0, hi = count;
        while (lo < hi) {
            uint32_t mid = (lo + hi) / 2;
            if (starts[mid] <= x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        uint16_t id = WHIR_LEAN_NONE;
        if (lo > 0 && x < ends[lo - 1]) {
            id = (uint16_t)(lo - 1);
        }
        colmap[x] = id;
    }
}

// `(w(x), f(x))` from the shares; returns false if empty (WHIR_LEAN_NONE).
__device__ __forceinline__ bool whir_lean_value_opt(const uint16_t *__restrict__ colmap,
                                                    const uint64_t *__restrict__ shares,
                                                    const uint64_t *__restrict__ eqbuf,
                                                    const uint64_t *__restrict__ data, uint64_t x,
                                                    Fe3 &w, uint64_t &f) {
    uint16_t id = colmap[x];
    if (id == WHIR_LEAN_NONE) {
        return false;
    }
    const uint64_t *share = shares + (uint64_t)id * WHIR_LEAN_SHARE_WORDS;
    uint64_t row = x - share[0];
    f = data[share[1] + row];
    uint64_t lo_bits = share[2];
    uint64_t hi_at = (share[3] + (row >> lo_bits)) * 3;
    uint64_t lo_at = (share[4] + (row & ((1ull << lo_bits) - 1))) * 3;
    Fe3 eq = ext3::mul(ext3::make(eqbuf[hi_at], eqbuf[hi_at + 1], eqbuf[hi_at + 2]),
                       ext3::make(eqbuf[lo_at], eqbuf[lo_at + 1], eqbuf[lo_at + 2]));
    w = ext3::mul(ext3::make(share[5], share[6], share[7]), eq);
    return true;
}

// `(w(x), f(x))` from the shares.
__device__ __forceinline__ void whir_lean_value(const uint16_t *__restrict__ colmap,
                                                const uint64_t *__restrict__ shares,
                                                const uint64_t *__restrict__ eqbuf,
                                                const uint64_t *__restrict__ data, uint64_t x,
                                                Fe3 &w, uint64_t &f) {
    if (!whir_lean_value_opt(colmap, shares, eqbuf, data, x, w, f)) {
        w = ext3::zero();
        f = 0;
    }
}

// One rest-position's share of round `s` (1-based) over `n` variables: the
// factors at `(p ‖ b ‖ rest)` for the `2^(s−1)` bound prefixes `p` (weights
// `eqc[p]`) and `b ∈ {0, 1}`, evaluated at each node `t` as `lo + t·(hi − lo)`
// and multiplied — the product rule the opening's program is.
__device__ void whir_lean_round_at(const uint16_t *__restrict__ colmap,
                                   const uint64_t *__restrict__ shares,
                                   const uint64_t *__restrict__ eqbuf,
                                   const uint64_t *__restrict__ data, uint32_t n, uint32_t s,
                                   const uint64_t *__restrict__ eqc,
                                   const uint64_t *__restrict__ d_t, uint32_t num_t,
                                   uint64_t rest, Fe3 *acc) {
    uint32_t below = n - s;  // bits under the round's variable
    uint64_t half = 1ull << below;
    Fe3 w_lo = ext3::zero(), w_hi = ext3::zero(), f_lo = ext3::zero(), f_hi = ext3::zero();
    uint64_t prefixes = 1ull << (s - 1);
    for (uint64_t p = 0; p < prefixes; ++p) {
        Fe3 c = ext3::make(eqc[p * 3], eqc[p * 3 + 1], eqc[p * 3 + 2]);
        uint64_t x_lo = (p << (below + 1)) | rest;
        Fe3 w;
        uint64_t f;
        if (whir_lean_value_opt(colmap, shares, eqbuf, data, x_lo, w, f)) {
            w_lo = ext3::add(w_lo, ext3::mul(c, w));
            f_lo = ext3::add(f_lo, ext3::mul_base(c, f));
        }
        if (whir_lean_value_opt(colmap, shares, eqbuf, data, x_lo | half, w, f)) {
            w_hi = ext3::add(w_hi, ext3::mul(c, w));
            f_hi = ext3::add(f_hi, ext3::mul_base(c, f));
        }
    }
    Fe3 w_d = ext3::sub(w_hi, w_lo), f_d = ext3::sub(f_hi, f_lo);
    for (uint32_t ti = 0; ti < num_t; ++ti) {
        Fe3 t = ext3::make(d_t[ti * 3], d_t[ti * 3 + 1], d_t[ti * 3 + 2]);
        Fe3 w_t, f_t;
        if (t.b == 0 && t.c == 0 && t.a <= 3) {
            if (t.a == 0) {
                w_t = w_lo;
                f_t = f_lo;
            } else if (t.a == 1) {
                w_t = w_hi;
                f_t = f_hi;
            } else if (t.a == 2) {
                w_t = ext3::add(w_hi, w_d);
                f_t = ext3::add(f_hi, f_d);
            } else {
                w_t = ext3::add(w_hi, ext3::add(w_d, w_d));
                f_t = ext3::add(f_hi, ext3::add(f_d, f_d));
            }
        } else {
            w_t = ext3::add(w_lo, ext3::mul(t, w_d));
            f_t = ext3::add(f_lo, ext3::mul(t, f_d));
        }
        acc[ti] = ext3::add(acc[ti], ext3::mul(w_t, f_t));
    }
}

#if defined(__CUDACC__)
#define WHIR_LAUNCH_BOUNDS(...) __launch_bounds__(__VA_ARGS__)
#else
#define WHIR_LAUNCH_BOUNDS(...)
#endif

// Round `s`'s evaluations at the `num_t` nodes, one partial per (node, block) in
// `sum_partials_ext3`'s layout. Grid-stride over the `2^(n−s)` rest positions.
extern "C" __global__ WHIR_LAUNCH_BOUNDS(256, 2) void whir_lean_round(
    const uint16_t *__restrict__ colmap, const uint64_t *__restrict__ shares,
    const uint64_t *__restrict__ eqbuf, const uint64_t *__restrict__ data, uint32_t n, uint32_t s,
    const uint64_t *__restrict__ eqc, const uint64_t *__restrict__ d_t, uint32_t num_t,
    uint64_t *__restrict__ d_partials) {
    Fe3 acc[WHIR_LEAN_MAX_T];
    for (uint32_t ti = 0; ti < num_t; ++ti) acc[ti] = ext3::zero();
    uint64_t rests = 1ull << (n - s);
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t rest = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; rest < rests;
         rest += stride) {
        whir_lean_round_at(colmap, shares, eqbuf, data, n, s, eqc, d_t, num_t, rest, acc);
    }
    extern __shared__ uint64_t shared[];
#if defined(__CUDA_ARCH__)
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint32_t ti = 0; ti < num_t; ++ti) {
        Fe3 v = acc[ti];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            Fe3 o = ext3::make(__shfl_sync(0xffffffffu, v.a, (int)(lane ^ off)),
                               __shfl_sync(0xffffffffu, v.b, (int)(lane ^ off)),
                               __shfl_sync(0xffffffffu, v.c, (int)(lane ^ off)));
            v = ext3::add(v, o);
        }
        if (lane == 0) {
            shared[warp * 3 + 0] = v.a;
            shared[warp * 3 + 1] = v.b;
            shared[warp * 3 + 2] = v.c;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            Fe3 sum = ext3::zero();
            for (unsigned w = 0; w < warps; ++w) {
                sum = ext3::add(sum,
                                ext3::make(shared[w * 3], shared[w * 3 + 1], shared[w * 3 + 2]));
            }
            uint64_t at = ((uint64_t)ti * gridDim.x + blockIdx.x) * 3;
            d_partials[at + 0] = sum.a;
            d_partials[at + 1] = sum.b;
            d_partials[at + 2] = sum.c;
        }
        __syncthreads();
    }
#else
    for (uint32_t ti = 0; ti < num_t; ++ti) {
        shared[threadIdx.x * 3 + 0] = acc[ti].a;
        shared[threadIdx.x * 3 + 1] = acc[ti].b;
        shared[threadIdx.x * 3 + 2] = acc[ti].c;
        __syncthreads();
        for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
            if (threadIdx.x < width) {
                Fe3 x = ext3::make(shared[threadIdx.x * 3], shared[threadIdx.x * 3 + 1],
                                   shared[threadIdx.x * 3 + 2]);
                Fe3 y = ext3::make(shared[(threadIdx.x + width) * 3],
                                   shared[(threadIdx.x + width) * 3 + 1],
                                   shared[(threadIdx.x + width) * 3 + 2]);
                Fe3 sum = ext3::add(x, y);
                shared[threadIdx.x * 3 + 0] = sum.a;
                shared[threadIdx.x * 3 + 1] = sum.b;
                shared[threadIdx.x * 3 + 2] = sum.c;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            uint64_t at = ((uint64_t)ti * gridDim.x + blockIdx.x) * 3;
            d_partials[at + 0] = shared[0];
            d_partials[at + 1] = shared[1];
            d_partials[at + 2] = shared[2];
        }
        __syncthreads();
    }
#endif
}

// The factors bound at the `bound` challenges so far, materialised:
// `out[y] = Σ_b eqfull[b] · factor(b ‖ y)` over the `2^bound` prefixes, for the
// weight and the (lifted) message, `2^(n − bound)` extension values each.
__device__ void whir_lean_materialize_at(const uint16_t *__restrict__ colmap,
                                         const uint64_t *__restrict__ shares,
                                         const uint64_t *__restrict__ eqbuf,
                                         const uint64_t *__restrict__ data, uint32_t n,
                                         uint32_t bound, const uint64_t *__restrict__ eqfull,
                                         uint64_t y, Fe3 &w_out, Fe3 &f_out) {
    uint32_t below = n - bound;
    Fe3 w_acc = ext3::zero(), f_acc = ext3::zero();
    uint64_t prefixes = 1ull << bound;
    for (uint64_t p = 0; p < prefixes; ++p) {
        Fe3 w;
        uint64_t f;
        if (whir_lean_value_opt(colmap, shares, eqbuf, data, (p << below) | y, w, f)) {
            Fe3 c = ext3::make(eqfull[p * 3], eqfull[p * 3 + 1], eqfull[p * 3 + 2]);
            w_acc = ext3::add(w_acc, ext3::mul(c, w));
            f_acc = ext3::add(f_acc, ext3::mul_base(c, f));
        }
    }
    w_out = w_acc;
    f_out = f_acc;
}

extern "C" __global__ void whir_lean_materialize(const uint16_t *__restrict__ colmap,
                                                 const uint64_t *__restrict__ shares,
                                                 const uint64_t *__restrict__ eqbuf,
                                                 const uint64_t *__restrict__ data, uint32_t n,
                                                 uint32_t bound,
                                                 const uint64_t *__restrict__ eqfull,
                                                 uint64_t *__restrict__ out_w,
                                                 uint64_t *__restrict__ out_f) {
    uint64_t len = 1ull << (n - bound);
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t y = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; y < len; y += stride) {
        Fe3 w, f;
        whir_lean_materialize_at(colmap, shares, eqbuf, data, n, bound, eqfull, y, w, f);
        out_w[y * 3] = w.a;
        out_w[y * 3 + 1] = w.b;
        out_w[y * 3 + 2] = w.c;
        out_f[y * 3] = f.a;
        out_f[y * 3 + 1] = f.b;
        out_f[y * 3 + 2] = f.c;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// THE LEAN ROUNDS FROM ONE PASS OVER THE MESSAGE: THE TILE FORM.
//
// `whir_lean_round` walks every stack position in every round and rebuilds the
// weight there. The walk is not needed more than once. Cut the stack into TILES
// of `2^u` positions, `u` no more than the smallest column's variables: columns
// sit at multiples of their own size, so a tile lies inside one column or one
// gap, and inside a column
//
//   w(T, j) = ω(T) · eq(λ, j),    ω(T) = scale · eq(z_hi, T − first tile),
//
// with `λ` the last `u` coordinates of the column's point and `z_hi` the rest.
// Columns with the same `λ` are one CLASS, named by where its `eq(λ, ·)` table
// sits in `eqbuf` (the shares' `lo_at`, which the host gives once per class).
//
// A COLUMN OF TILES is the `2^L` tiles that differ only in the `L` top bits
// the lean rounds bind. Number the classes met in it `κ = 0, 1, …` (its
// SLOTS, at most `2^L`) and define, over the tiles,
//
//   Ω_κ(T) = ω(T) if tile T is of slot κ, else 0
//   Φ_κ(T) = Σ_j eq(λ_κ, j) · f(T, j)
//
// Then the first `L` round polynomials of the opening are the first `L` round
// polynomials of the sumcheck of `Σ_κ Ω_κ·Φ_κ` over the tiles, at the same
// challenges: bound in its first `s` variables the weight at `(R, j)` is
// `Σ_κ Ω̃_κ(R)·eq(λ_κ, j)` — the slot numbering depends only on the bits of `R`
// below the lean rounds — and `Σ_j eq(λ_κ, j)·f̃(R, j) = Φ̃_κ(R)`.
//
// So `Φ` is one pass over the message, three products a position and class,
// `Ω` one product a tile, and every round after that reads `2^(n−u)` values a
// slot instead of `2^n` positions. Bound at the rounds' challenges, the weight
// is `Σ_κ Ω_κ^bound(R)·eq(λ_κ, j)` and the message is what
// `whir_lean_materialize` writes: `whir_tile_materialize` writes both from the
// tile form, with no position map.
//
// ★ EQUAL, not raw-identical, as the share form above is: the same field
// elements by another sequence of operations. The bound message alone is
// written by the share form's own sequence, so that table is raw-identical.
//
// The share rows are the share form's with `lo_bits = u` in every row. The
// tile map is `whir_lean_colmap` run over tiles (starts and ends in tiles).
// ─────────────────────────────────────────────────────────────────────────────

#define WHIR_TILE_MAX_SLOTS 8
#define WHIR_TILE_NO_SLOT 0xFFFFFFFFFFFFFFFFull

__device__ __forceinline__ Fe3 whir_load3(const uint64_t *__restrict__ at) {
    return ext3::make(at[0], at[1], at[2]);
}

__device__ __forceinline__ void whir_store3(uint64_t *__restrict__ at, const Fe3 &v) {
    at[0] = v.a;
    at[1] = v.b;
    at[2] = v.c;
}

// One column of tiles: its slots — `slot_lo[col·slots + κ]`, the class of slot
// `κ` or `NO_SLOT` — and `Ω` for its `2^lean` tiles, every slot written. `nu`
// is the tiles' variable count, `n − u`. The host promises `slots` is at least
// the classes any column meets.
__device__ void whir_tile_plan_at(const uint16_t *__restrict__ tilemap,
                                  const uint64_t *__restrict__ shares,
                                  const uint64_t *__restrict__ eqbuf, uint32_t nu, uint32_t lean,
                                  uint32_t u, uint32_t slots, uint64_t col,
                                  uint64_t *__restrict__ slot_lo, uint64_t *__restrict__ omega) {
    uint64_t cols = 1ull << (nu - lean);
    uint64_t tiles = 1ull << nu;
    uint64_t found[WHIR_TILE_MAX_SLOTS];
    uint32_t used = 0;
    for (uint64_t q = 0; q < (1ull << lean); ++q) {
        uint64_t tile = q * cols + col;
        uint16_t id = tilemap[tile];
        uint32_t slot = slots;
        Fe3 weight = ext3::zero();
        if (id != WHIR_LEAN_NONE) {
            const uint64_t *share = shares + (uint64_t)id * WHIR_LEAN_SHARE_WORDS;
            uint64_t lo_at = share[4];
            slot = 0;
            while (slot < used && found[slot] != lo_at) ++slot;
            if (slot == used && used < slots) {
                found[used] = lo_at;
                ++used;
            }
            uint64_t hi_at = (share[3] + (tile - (share[0] >> u))) * 3;
            weight = ext3::mul(ext3::make(share[5], share[6], share[7]), whir_load3(eqbuf + hi_at));
        }
        for (uint32_t s = 0; s < slots; ++s) {
            whir_store3(omega + ((uint64_t)s * tiles + tile) * 3,
                        s == slot ? weight : ext3::zero());
        }
    }
    for (uint32_t s = 0; s < slots; ++s) {
        slot_lo[col * slots + s] = s < used ? found[s] : WHIR_TILE_NO_SLOT;
    }
}

extern "C" __global__ void whir_tile_plan(const uint16_t *__restrict__ tilemap,
                                          const uint64_t *__restrict__ shares,
                                          const uint64_t *__restrict__ eqbuf, uint32_t nu,
                                          uint32_t lean, uint32_t u, uint32_t slots,
                                          uint64_t *__restrict__ slot_lo,
                                          uint64_t *__restrict__ omega) {
    uint64_t cols = 1ull << (nu - lean);
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t col = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; col < cols;
         col += stride) {
        whir_tile_plan_at(tilemap, shares, eqbuf, nu, lean, u, slots, col, slot_lo, omega);
    }
}

// `Φ_κ(tile)` for every slot of the tile's column, over the cells `first,
// first + step, …` of the tile: all of it at `(0, 1)`, one lane's part of it
// at `(lane, lanes)`. A tile no column covers, and a slot its column does not
// use, are zero.
__device__ void whir_tile_contract_at(const uint16_t *__restrict__ tilemap,
                                      const uint64_t *__restrict__ shares,
                                      const uint64_t *__restrict__ eqbuf,
                                      const uint64_t *__restrict__ data,
                                      const uint64_t *__restrict__ slot_lo, uint32_t nu,
                                      uint32_t lean, uint32_t u, uint32_t slots, uint64_t tile,
                                      uint64_t first, uint64_t step, Fe3 *acc) {
    for (uint32_t s = 0; s < slots; ++s) acc[s] = ext3::zero();
    uint16_t id = tilemap[tile];
    if (id == WHIR_LEAN_NONE) return;
    const uint64_t *share = shares + (uint64_t)id * WHIR_LEAN_SHARE_WORDS;
    const uint64_t *from = data + share[1] + ((tile - (share[0] >> u)) << u);
    const uint64_t *lo_of = slot_lo + (tile & ((1ull << (nu - lean)) - 1)) * slots;
    // Slots fill from zero, so the used ones are a prefix.
    const uint64_t *lo[WHIR_TILE_MAX_SLOTS];
    uint32_t used = 0;
    while (used < slots && lo_of[used] != WHIR_TILE_NO_SLOT) {
        lo[used] = eqbuf + lo_of[used] * 3;
        ++used;
    }
    uint64_t cells = 1ull << u;
    for (uint64_t j = first; j < cells; j += step) {
        uint64_t f = from[j];
        for (uint32_t s = 0; s < used; ++s) {
            acc[s] = ext3::add(acc[s], ext3::mul_base(whir_load3(lo[s] + j * 3), f));
        }
    }
}

// `Φ`, one thread a tile.
extern "C" __global__ void whir_tile_contract(const uint16_t *__restrict__ tilemap,
                                              const uint64_t *__restrict__ shares,
                                              const uint64_t *__restrict__ eqbuf,
                                              const uint64_t *__restrict__ data,
                                              const uint64_t *__restrict__ slot_lo, uint32_t nu,
                                              uint32_t lean, uint32_t u, uint32_t slots,
                                              uint64_t *__restrict__ phi) {
    uint64_t tiles = 1ull << nu;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t tile = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; tile < tiles;
         tile += stride) {
        Fe3 acc[WHIR_TILE_MAX_SLOTS];
        whir_tile_contract_at(tilemap, shares, eqbuf, data, slot_lo, nu, lean, u, slots, tile, 0,
                              1, acc);
        for (uint32_t s = 0; s < slots; ++s) {
            whir_store3(phi + ((uint64_t)s * tiles + tile) * 3, acc[s]);
        }
    }
}

// The block's threads' values summed into thread 0's `out`. Every thread of
// the block calls it, with its own `value`.
__device__ __forceinline__ void whir_tile_block_sum(const Fe3 &value, Fe3 &out) {
    extern __shared__ uint64_t shared[];
    whir_store3(shared + threadIdx.x * 3, value);
    __syncthreads();
    for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            Fe3 sum = ext3::add(whir_load3(shared + threadIdx.x * 3),
                                whir_load3(shared + (threadIdx.x + width) * 3));
            whir_store3(shared + threadIdx.x * 3, sum);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out = whir_load3(shared);
    __syncthreads();
}

// `Φ`, one block a tile: the block's threads take the tile's cells in turn, so
// a warp reads consecutive words, and their parts are summed in the block.
// The same values as `whir_tile_contract`. The block is a power of two.
extern "C" __global__ void whir_tile_contract_wide(const uint16_t *__restrict__ tilemap,
                                                   const uint64_t *__restrict__ shares,
                                                   const uint64_t *__restrict__ eqbuf,
                                                   const uint64_t *__restrict__ data,
                                                   const uint64_t *__restrict__ slot_lo,
                                                   uint32_t nu, uint32_t lean, uint32_t u,
                                                   uint32_t slots, uint64_t *__restrict__ phi) {
    uint64_t tiles = 1ull << nu;
    for (uint64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        Fe3 acc[WHIR_TILE_MAX_SLOTS];
        whir_tile_contract_at(tilemap, shares, eqbuf, data, slot_lo, nu, lean, u, slots, tile,
                              threadIdx.x, blockDim.x, acc);
        for (uint32_t s = 0; s < slots; ++s) {
            Fe3 sum = ext3::zero();
            whir_tile_block_sum(acc[s], sum);
            if (threadIdx.x == 0) {
                whir_store3(phi + ((uint64_t)s * tiles + tile) * 3, sum);
            }
        }
    }
}

// One pair's share of a round over the slot tables as they stand — `2·half`
// live values at the front of each, `stride` values apart: the product rule at
// each node, summed over the slots.
__device__ void whir_tile_round_at(const uint64_t *__restrict__ omega,
                                   const uint64_t *__restrict__ phi, uint64_t stride,
                                   uint32_t slots, uint64_t half,
                                   const uint64_t *__restrict__ d_t, uint32_t num_t, uint64_t i,
                                   Fe3 *acc) {
    for (uint32_t s = 0; s < slots; ++s) {
        const uint64_t *w = omega + (uint64_t)s * stride * 3;
        const uint64_t *f = phi + (uint64_t)s * stride * 3;
        Fe3 w_lo = whir_load3(w + i * 3), w_hi = whir_load3(w + (i + half) * 3);
        Fe3 f_lo = whir_load3(f + i * 3), f_hi = whir_load3(f + (i + half) * 3);
        Fe3 w_d = ext3::sub(w_hi, w_lo), f_d = ext3::sub(f_hi, f_lo);
        for (uint32_t ti = 0; ti < num_t; ++ti) {
            Fe3 t = whir_load3(d_t + ti * 3);
            Fe3 w_t = ext3::add(w_lo, ext3::mul(t, w_d));
            Fe3 f_t = ext3::add(f_lo, ext3::mul(t, f_d));
            acc[ti] = ext3::add(acc[ti], ext3::mul(w_t, f_t));
        }
    }
}

// A round's evaluations at the `num_t` nodes, one partial per (node, block) in
// `sum_partials_ext3`'s layout, as `whir_lean_round` leaves them.
extern "C" __global__ void whir_tile_round(const uint64_t *__restrict__ omega,
                                           const uint64_t *__restrict__ phi, uint64_t stride,
                                           uint32_t slots, uint64_t half,
                                           const uint64_t *__restrict__ d_t, uint32_t num_t,
                                           uint64_t *__restrict__ d_partials) {
    Fe3 acc[WHIR_LEAN_MAX_T];
    for (uint32_t ti = 0; ti < num_t; ++ti) acc[ti] = ext3::zero();
    uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < half; i += step) {
        whir_tile_round_at(omega, phi, stride, slots, half, d_t, num_t, i, acc);
    }
    for (uint32_t ti = 0; ti < num_t; ++ti) {
        Fe3 sum = ext3::zero();
        whir_tile_block_sum(acc[ti], sum);
        if (threadIdx.x == 0) {
            whir_store3(d_partials + ((uint64_t)ti * gridDim.x + blockIdx.x) * 3, sum);
        }
    }
}

// `x[i] ← x[i] + r·(x[i + half] − x[i])`: one table bound at a round's
// challenge, in place, the order `Mle::fix_first_variable` binds in.
__device__ __forceinline__ void whir_tile_fold_at(uint64_t *__restrict__ x, uint64_t half,
                                                  uint64_t i, const Fe3 &r) {
    Fe3 lo = whir_load3(x + i * 3), hi = whir_load3(x + (i + half) * 3);
    whir_store3(x + i * 3, ext3::add(lo, ext3::mul(r, ext3::sub(hi, lo))));
}

// Every slot table of `Ω` and of `Φ` bound at `r`.
extern "C" __global__ void whir_tile_fold(uint64_t *__restrict__ omega, uint64_t *__restrict__ phi,
                                          uint64_t stride, uint32_t slots, uint64_t half,
                                          const uint64_t *__restrict__ r) {
    Fe3 challenge = whir_load3(r);
    uint64_t tasks = 2ull * slots * half;
    uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < tasks;
         task += step) {
        uint64_t table = task / half;
        uint64_t i = task - table * half;
        uint64_t *x = table < slots ? omega + table * stride * 3 : phi + (table - slots) * stride * 3;
        whir_tile_fold_at(x, half, i, challenge);
    }
}

// The factors at the `bound` challenges so far, from the tile form, at
// `y < 2^(n − bound)`: what `whir_lean_materialize_at` writes there, without a
// position map. The weight is `Σ_κ Ω_κ(t)·eq(λ_κ, j)` over the slots of the
// column of tile `t = y >> u`, `j` the cell in it, with `Ω` bound at the same
// challenges: EQUAL to the share form's weight. The message is the share
// form's own sequence, `Σ_p eqfull[p]·f(p ‖ y)` with a gap's cells zero, each
// cell found through the tile map: RAW-identical to it.
__device__ void whir_tile_materialize_at(const uint16_t *__restrict__ tilemap,
                                         const uint64_t *__restrict__ shares,
                                         const uint64_t *__restrict__ eqbuf,
                                         const uint64_t *__restrict__ data,
                                         const uint64_t *__restrict__ slot_lo,
                                         const uint64_t *__restrict__ omega, uint32_t n,
                                         uint32_t lean, uint32_t u, uint32_t slots,
                                         uint32_t bound, const uint64_t *__restrict__ eqfull,
                                         uint64_t y, Fe3 &w_out, Fe3 &f_out) {
    uint32_t nu = n - u;
    uint64_t tiles = 1ull << nu;
    uint64_t tile = y >> u, j = y & ((1ull << u) - 1);
    uint64_t column = tile & ((1ull << (nu - lean)) - 1);  // below the lean rounds' bits
    const uint64_t *lo_of = slot_lo + column * slots;
    Fe3 w = ext3::zero();
    for (uint32_t s = 0; s < slots && lo_of[s] != WHIR_TILE_NO_SLOT; ++s) {
        w = ext3::add(w, ext3::mul(whir_load3(omega + ((uint64_t)s * tiles + tile) * 3),
                                   whir_load3(eqbuf + (lo_of[s] + j) * 3)));
    }
    uint32_t below = n - bound;
    Fe3 f_acc = ext3::zero();
    uint64_t prefixes = 1ull << bound;
    for (uint64_t p = 0; p < prefixes; ++p) {
        Fe3 c = whir_load3(eqfull + p * 3);
        uint64_t x = (p << below) | y;
        uint16_t id = tilemap[x >> u];
        uint64_t f = 0;
        if (id != WHIR_LEAN_NONE) {
            const uint64_t *share = shares + (uint64_t)id * WHIR_LEAN_SHARE_WORDS;
            f = data[share[1] + (x - share[0])];
        }
        f_acc = ext3::add(f_acc, ext3::mul_base(c, f));
    }
    w_out = w;
    f_out = f_acc;
}

extern "C" __global__ void whir_tile_materialize(
    const uint16_t *__restrict__ tilemap, const uint64_t *__restrict__ shares,
    const uint64_t *__restrict__ eqbuf, const uint64_t *__restrict__ data,
    const uint64_t *__restrict__ slot_lo, const uint64_t *__restrict__ omega, uint32_t n,
    uint32_t lean, uint32_t u, uint32_t slots, uint32_t bound,
    const uint64_t *__restrict__ eqfull, uint64_t *__restrict__ out_w,
    uint64_t *__restrict__ out_f) {
    uint64_t len = 1ull << (n - bound);
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t y = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; y < len; y += stride) {
        Fe3 w, f;
        whir_tile_materialize_at(tilemap, shares, eqbuf, data, slot_lo, omega, n, lean, u, slots,
                                 bound, eqfull, y, w, f);
        whir_store3(out_w + y * 3, w);
        whir_store3(out_f + y * 3, f);
    }
}

// The same values against tables already written — the share form's, when a
// checking opening writes them — as canonical limbs: one is added to
// `*differing` for every position where either factor differs.
extern "C" __global__ void whir_tile_materialize_check(
    const uint16_t *__restrict__ tilemap, const uint64_t *__restrict__ shares,
    const uint64_t *__restrict__ eqbuf, const uint64_t *__restrict__ data,
    const uint64_t *__restrict__ slot_lo, const uint64_t *__restrict__ omega, uint32_t n,
    uint32_t lean, uint32_t u, uint32_t slots, uint32_t bound,
    const uint64_t *__restrict__ eqfull, const uint64_t *__restrict__ table_w,
    const uint64_t *__restrict__ table_f, unsigned long long *__restrict__ differing) {
    uint64_t len = 1ull << (n - bound);
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t y = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; y < len; y += stride) {
        Fe3 w, f;
        whir_tile_materialize_at(tilemap, shares, eqbuf, data, slot_lo, omega, n, lean, u, slots,
                                 bound, eqfull, y, w, f);
        Fe3 mw = ext3::canonical(w), mf = ext3::canonical(f);
        Fe3 tw = ext3::canonical(whir_load3(table_w + y * 3));
        Fe3 tf = ext3::canonical(whir_load3(table_f + y * 3));
        if (mw.a != tw.a || mw.b != tw.b || mw.c != tw.c || mf.a != tf.a || mf.b != tf.b ||
            mf.c != tf.c) {
            atomicAdd(differing, 1ull);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// A chain's successor from its bound message.
//
// The fold of a committed codeword is the encoding of the message its rounds
// bound, on the folded domain — so the successor can be encoded from the
// `2^(n−k)` message instead of folded from the `2^(n+blowup)` codeword. The
// encoding is the base field's (Möbius, the lift's spread, the NTT), and it is
// linear over the base field, so an ext3 message is encoded one limb at a
// time: each limb comes out of the interleaved message as a plane, is encoded
// as a base-field codeword, and goes back into its place in the interleaved
// successor.
// ─────────────────────────────────────────────────────────────────────────────

// `plane[i] = values[3·i + limb]` for `i < n`.
extern "C" __global__ void ext3_limb_gather(const uint64_t *__restrict__ values, uint64_t n,
                                            uint32_t limb, uint64_t *__restrict__ plane) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    plane[i] = values[i * 3 + limb];
}

// `values[3·i + limb] = plane[i]` for `i < n`.
extern "C" __global__ void ext3_limb_scatter(const uint64_t *__restrict__ plane, uint64_t n,
                                             uint32_t limb, uint64_t *__restrict__ values) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    values[i * 3 + limb] = plane[i];
}

// Fused coalesced 3-plane gather: reads `3·256` contiguous u64s from `values` into shared memory
// and writes `p0[i], p1[i], p2[i]` coalesced (1 pass instead of 3 strided reads).
extern "C" __global__ WHIR_LAUNCH_BOUNDS(256) void ext3_limb_gather3(
    const uint64_t *__restrict__ values, uint64_t n, uint64_t *__restrict__ p0,
    uint64_t *__restrict__ p1, uint64_t *__restrict__ p2) {
    __shared__ uint64_t smem[256 * 3];
    const uint32_t tid = threadIdx.x;
    const uint64_t base = (uint64_t)blockIdx.x * 256ull;
    const uint64_t count = base < n ? ((n - base) < 256ull ? (n - base) : 256ull) : 0ull;
    const uint64_t total_words = count * 3ull;
    const uint64_t *src = values + base * 3ull;
    for (uint64_t w = tid; w < total_words; w += 256ull) {
        smem[w] = src[w];
    }
    __syncthreads();
    if (tid < count) {
        const uint64_t i = base + tid;
        p0[i] = smem[tid * 3 + 0];
        p1[i] = smem[tid * 3 + 1];
        p2[i] = smem[tid * 3 + 2];
    }
}

// Fused coalesced 3-plane scatter: reads `p0[i], p1[i], p2[i]` coalesced into shared memory and
// writes `3·256` contiguous u64s to `values` (eliminates 3x strided read-modify-write in GDDR7).
extern "C" __global__ WHIR_LAUNCH_BOUNDS(256) void ext3_limb_scatter3(
    const uint64_t *__restrict__ p0, const uint64_t *__restrict__ p1,
    const uint64_t *__restrict__ p2, uint64_t n, uint64_t *__restrict__ values) {
    __shared__ uint64_t smem[256 * 3];
    const uint32_t tid = threadIdx.x;
    const uint64_t base = (uint64_t)blockIdx.x * 256ull;
    const uint64_t count = base < n ? ((n - base) < 256ull ? (n - base) : 256ull) : 0ull;
    if (tid < count) {
        const uint64_t i = base + tid;
        smem[tid * 3 + 0] = p0[i];
        smem[tid * 3 + 1] = p1[i];
        smem[tid * 3 + 2] = p2[i];
    }
    __syncthreads();
    const uint64_t total_words = count * 3ull;
    uint64_t *dst = values + base * 3ull;
    for (uint64_t w = tid; w < total_words; w += 256ull) {
        dst[w] = smem[w];
    }
}
