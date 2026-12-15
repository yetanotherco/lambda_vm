// One sumcheck round over the Boolean hypercube, for a batch given as
// straight-line code over its factors (`multilinear::program::Program`, lowered
// by `crypto/multilinear/src/gpu.rs`).
//
// Design:
//   * One thread per (cube index, interpolation node), grid-stride in both:
//     `blockIdx.x` walks the cube and `blockIdx.y` the nodes. A late round has
//     a cube smaller than the device is wide and nothing left to hide the slot
//     file's latency behind, and the nodes are the only parallelism left to
//     give it. The nodes stay the inner loop, so a factor's `lo` and `hi` are
//     read once and stay in cache across the nodes a block owns.
//   * Every value is ext3 — the sumcheck runs in one field, and the factors
//     were lifted when they were built.
//   * The lowering assigns each step a slot with liveness reuse, so the
//     per-thread scratch is the program's max live set, not its step count
//     (25k steps on the precompile tables). Slots are strided by thread:
//     slot `s` component `k` is `d_slots[(s*EXT_DEGREE + k) * num_threads + tid]`.
//   * The round sums over the whole cube, so each block reduces its threads in
//     shared memory and writes one partial per interpolation node. Field
//     addition is associative and Goldilocks compares canonically, so the
//     order the partials are summed in is not observable.
//
// Op tags and the node packing MUST stay in sync with
// `crypto/multilinear/src/gpu.rs`.

#include "goldilocks.cuh"
#include "extension.cuh"

using extension::Fe;

#ifdef LAMBDA_VM_EXT4
#define EXT_PARAMS(x) uint64_t x##0, uint64_t x##1, uint64_t x##2, uint64_t x##3
#define EXT_ARGS(x) x##0, x##1, x##2, x##3
#else
#define EXT_PARAMS(x) uint64_t x##0, uint64_t x##1, uint64_t x##2
#define EXT_ARGS(x) x##0, x##1, x##2
#endif

#define OP_FIXED 0u
#define OP_VAR 1u
#define OP_ADD 2u
#define OP_SUB 3u
#define OP_MUL 4u
#define OP_NEG 5u

// Interpolation nodes a round can ask for. The host declines above this.
#define MAX_NODES 16

// A lowered step: `word0 = op | (a << 32)`, `word1 = b | (res << 32)`.
struct Node {
    uint32_t op, a, b, res;
};

__device__ __forceinline__ Node load_node(const uint64_t *d_nodes, uint64_t i) {
    uint64_t w0 = d_nodes[2 * i];
    uint64_t w1 = d_nodes[2 * i + 1];
    Node n;
    n.op = (uint32_t)(w0 & 0xFFFFFFFFull);
    n.a = (uint32_t)(w0 >> 32);
    n.b = (uint32_t)(w1 & 0xFFFFFFFFull);
    n.res = (uint32_t)(w1 >> 32);
    return n;
}

__device__ __forceinline__ Fe load_ext(const uint64_t *p) {
    return extension::load(p);
}

__device__ __forceinline__ Fe load_slot(const uint64_t *slots, uint64_t stride, uint32_t slot) {
    const uint64_t *p = slots + (uint64_t)slot * EXT_DEGREE * stride;
    return extension::load(p, stride);
}

__device__ __forceinline__ void store_slot(uint64_t *slots, uint64_t stride, uint32_t slot,
                                           const Fe &v) {
    uint64_t *p = slots + (uint64_t)slot * EXT_DEGREE * stride;
    extension::store(p, v, stride);
}

// The program's value at cube index `j`, with every factor extended to the
// interpolation node `t`: `f(j) + t·(f(j + half) − f(j))`.
//
// `INT` (`sumcheck::int_nodes`): the node is a base-field
// integer `(k, 0, 0)` — every round's nodes are `1..=D` — so `t·(hi − lo)` is
// the componentwise `k·(hi − lo)`: three products where the full multiply
// spends nine. The same value; the host only takes this variant when every
// node's upper limbs are zero.
template <bool INT>
__device__ __forceinline__ Fe eval_program_t(const uint64_t *__restrict__ d_nodes,
                                              uint64_t num_nodes,
                                              const uint64_t *__restrict__ d_consts,
                                              const uint64_t *const *__restrict__ d_factors,
                                              uint64_t j, uint64_t half, const Fe &t,
                                              uint64_t *slots, uint64_t stride,
                                              uint32_t root_slot) {
    for (uint64_t i = 0; i < num_nodes; i++) {
        Node nd = load_node(d_nodes, i);
        switch (nd.op) {
        case OP_VAR: {
            const uint64_t *column = d_factors[nd.a];
            Fe lo = load_ext(column + j * EXT_DEGREE);
            Fe hi = load_ext(column + (j + half) * EXT_DEGREE);
            Fe v = INT ? extension::add(lo, extension::mul_base(extension::sub(hi, lo), t[0]))
                        : extension::add(lo, extension::mul(t, extension::sub(hi, lo)));
            store_slot(slots, stride, nd.res, v);
            break;
        }
        case OP_FIXED:
            store_slot(slots, stride, nd.res, load_ext(d_consts + (uint64_t)nd.a * EXT_DEGREE));
            break;
        case OP_ADD:
            store_slot(slots, stride, nd.res,
                       extension::add(load_slot(slots, stride, nd.a), load_slot(slots, stride, nd.b)));
            break;
        case OP_SUB:
            store_slot(slots, stride, nd.res,
                       extension::sub(load_slot(slots, stride, nd.a), load_slot(slots, stride, nd.b)));
            break;
        case OP_MUL:
            store_slot(slots, stride, nd.res,
                       extension::mul(load_slot(slots, stride, nd.a), load_slot(slots, stride, nd.b)));
            break;
        case OP_NEG:
            store_slot(slots, stride, nd.res, extension::neg(load_slot(slots, stride, nd.a)));
            break;
        default:
            break;
        }
    }
    return load_slot(slots, stride, root_slot);
}

__device__ __forceinline__ Fe eval_program(const uint64_t *__restrict__ d_nodes,
                                            uint64_t num_nodes,
                                            const uint64_t *__restrict__ d_consts,
                                            const uint64_t *const *__restrict__ d_factors,
                                            uint64_t j, uint64_t half, const Fe &t,
                                            uint64_t *slots, uint64_t stride, uint32_t root_slot) {
    return eval_program_t<false>(d_nodes, num_nodes, d_consts, d_factors, j, half, t, slots,
                                 stride, root_slot);
}

// Capped at the block size the launcher uses and two blocks per SM: without a
// bound the compiler spends 67 registers a thread and occupancy stops at half.
template <bool INT>
__device__ __forceinline__ void sumcheck_round_body(
    const uint64_t *const *__restrict__ d_factors, uint64_t half,
    const uint64_t *__restrict__ d_nodes, uint64_t num_nodes,
    const uint64_t *__restrict__ d_consts, uint32_t root_slot,
    const uint64_t *__restrict__ d_t, uint32_t num_t, uint64_t *__restrict__ d_slots,
    uint64_t *__restrict__ d_partials);

extern "C" __global__ __launch_bounds__(256, 2) void sumcheck_round_ext3(
    // one device pointer per factor; factor `k` at cube index `j`, component
    // `c`, is `d_factors[k][j*EXT_DEGREE + c]`
    const uint64_t *const *__restrict__ d_factors,
    // cube indices this round: `lo` at `j`, `hi` at `j + half`
    uint64_t half,
    // the program
    const uint64_t *__restrict__ d_nodes, uint64_t num_nodes,
    const uint64_t *__restrict__ d_consts, uint32_t root_slot,
    // interpolation nodes, ext3
    const uint64_t *__restrict__ d_t, uint32_t num_t,
    // per-thread slot file
    uint64_t *__restrict__ d_slots,
    // out: one partial per (node, block), ext3
    uint64_t *__restrict__ d_partials) {
    sumcheck_round_body<false>(d_factors, half, d_nodes, num_nodes, d_consts, root_slot, d_t,
                               num_t, d_slots, d_partials);
}

// The same round with integer nodes: see `eval_program_t`.
extern "C" __global__ __launch_bounds__(256, 2) void sumcheck_round_ext3_int(
    const uint64_t *const *__restrict__ d_factors, uint64_t half,
    const uint64_t *__restrict__ d_nodes, uint64_t num_nodes,
    const uint64_t *__restrict__ d_consts, uint32_t root_slot,
    const uint64_t *__restrict__ d_t, uint32_t num_t, uint64_t *__restrict__ d_slots,
    uint64_t *__restrict__ d_partials) {
    sumcheck_round_body<true>(d_factors, half, d_nodes, num_nodes, d_consts, root_slot, d_t,
                              num_t, d_slots, d_partials);
}

template <bool INT>
__device__ __forceinline__ void sumcheck_round_body(
    const uint64_t *const *__restrict__ d_factors, uint64_t half,
    const uint64_t *__restrict__ d_nodes, uint64_t num_nodes,
    const uint64_t *__restrict__ d_consts, uint32_t root_slot,
    const uint64_t *__restrict__ d_t, uint32_t num_t, uint64_t *__restrict__ d_slots,
    uint64_t *__restrict__ d_partials) {
    // The slot file is per thread and a thread is a (cube index, node) pair,
    // so both grid dimensions go into the address.
    uint64_t tid = ((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t num_threads = (uint64_t)gridDim.x * gridDim.y * blockDim.x;
    uint64_t *slots = d_slots + tid;

    uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t index_stride = (uint64_t)gridDim.x * blockDim.x;

    // Each node belongs to exactly one `blockIdx.y`, so the partial it writes
    // below has one writer whatever the grid's second dimension is.
    Fe acc[MAX_NODES];
    for (uint32_t ti = blockIdx.y; ti < num_t; ti += gridDim.y) {
        acc[ti] = extension::zero();
    }

    for (uint64_t j = index; j < half; j += index_stride) {
        for (uint32_t ti = blockIdx.y; ti < num_t; ti += gridDim.y) {
            Fe t = load_ext(d_t + (uint64_t)ti * EXT_DEGREE);
            Fe v = eval_program_t<INT>(d_nodes, num_nodes, d_consts, d_factors, j, half, t,
                                        slots, num_threads, root_slot);
            acc[ti] = extension::add(acc[ti], v);
        }
    }

    // One node at a time through the same shared buffer: the round's degree is
    // a handful, and a buffer per node would bound the block size instead.
    extern __shared__ uint64_t shared[];
    for (uint32_t ti = blockIdx.y; ti < num_t; ti += gridDim.y) {
        extension::store(shared + threadIdx.x * EXT_DEGREE, acc[ti]);
        __syncthreads();
        for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
            if (threadIdx.x < width) {
                Fe x = load_ext(shared + threadIdx.x * EXT_DEGREE);
                Fe y = load_ext(shared + (threadIdx.x + width) * EXT_DEGREE);
                Fe sum = extension::add(x, y);
                extension::store(shared + threadIdx.x * EXT_DEGREE, sum);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            uint64_t at = ((uint64_t)ti * gridDim.x + blockIdx.x) * EXT_DEGREE;
            extension::store(d_partials + at, extension::load(shared));
        }
        __syncthreads();
    }
}

// Sums a round's per-block partials, one block per interpolation node.
//
// The round leaves `num_t × blocks` extension values and the transcript wants
// `num_t`. Reducing them here instead of on the host is what keeps a round's
// answer at a few dozen bytes: the partials are megabytes for a wide launch,
// and every round of every sumcheck waits for that copy.
extern "C" __global__ void sum_partials_ext3(const uint64_t *__restrict__ d_partials,
                                             uint64_t blocks, uint64_t *__restrict__ out) {
    const uint64_t *base = d_partials + (uint64_t)blockIdx.x * blocks * EXT_DEGREE;
    Fe acc = extension::zero();
    for (uint64_t i = threadIdx.x; i < blocks; i += blockDim.x) {
        acc = extension::add(acc, load_ext(base + i * EXT_DEGREE));
    }
    extern __shared__ uint64_t shared[];
    extension::store(shared + threadIdx.x * EXT_DEGREE, acc);
    __syncthreads();
    for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            Fe x = load_ext(shared + threadIdx.x * EXT_DEGREE);
            Fe y = load_ext(shared + (threadIdx.x + width) * EXT_DEGREE);
            Fe sum = extension::add(x, y);
            extension::store(shared + threadIdx.x * EXT_DEGREE, sum);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint64_t *at = out + (uint64_t)blockIdx.x * EXT_DEGREE;
        extension::store(at, extension::load(shared));
    }
}

// A round's sums without the second launch (`LAMBDA_VM_ARGUE_ROUND_SLOT`): every block of a `_slot`
// kernel calls this once its partials are written (`rows × gridDim.x` of them, row `r`'s at
// `(r·gridDim.x + b)·3`). The last block to finish — the ticket says which — sums each row's
// partials in `sum_partials_ext3`'s order exactly (256 lanes, lane `v` adding partials `v, v + 256,
// …` from zero, then the halving tree), so the sums are the limbs today's second launch writes;
// then it puts them in `d_slot[0 .. 3·rows)`, resets the ticket for the next launch, and writes
// `seq` to `d_slot[96]` last, behind a system fence: a host that reads `seq` there finds the sums
// before it.
//
// `d_slot` is pinned host memory mapped into the card (`crate::device::MappedSlot`). The shared
// buffer needs `max(blockDim.x, 256)·3 + 1` u64.
__device__ void slot_sums(const uint64_t *d_partials, uint32_t rows, unsigned int *d_ticket,
                          uint64_t *d_slot, uint64_t seq) {
    extern __shared__ uint64_t shared[];
    const uint32_t lanes = 256;
    uint64_t *last = shared + EXT_DEGREE * (blockDim.x > lanes ? blockDim.x : lanes);
    __syncthreads();
    if (threadIdx.x == 0) {
        // This block's partials, out before its ticket.
        __threadfence();
        unsigned int ticket = atomicAdd(d_ticket, 1u);
        *last = ticket == gridDim.x * gridDim.y - 1;
    }
    __syncthreads();
    if (!*last) return;
    // Every other block's partials, seen after its ticket.
    __threadfence();
    const uint64_t blocks = gridDim.x;
    for (uint32_t row = 0; row < rows; row++) {
        const volatile uint64_t *base = d_partials + (uint64_t)row * blocks * EXT_DEGREE;
        for (uint32_t v = threadIdx.x; v < lanes; v += blockDim.x) {
            Fe acc = extension::zero();
            for (uint64_t i = v; i < blocks; i += lanes) {
                acc = extension::add(acc, extension::load(base + i * EXT_DEGREE));
            }
            extension::store(shared + v * EXT_DEGREE, acc);
        }
        __syncthreads();
        for (uint32_t width = lanes / 2; width > 0; width >>= 1) {
            for (uint32_t v = threadIdx.x; v < width; v += blockDim.x) {
                Fe sum = extension::add(load_ext(shared + v * EXT_DEGREE), load_ext(shared + (v + width) * EXT_DEGREE));
                extension::store(shared + v * EXT_DEGREE, sum);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            extension::store(d_slot + row * EXT_DEGREE, extension::load(shared));
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *d_ticket = 0;
        __threadfence_system();
        *(volatile uint64_t *)(d_slot + 32 * EXT_DEGREE) = seq;
    }
}

// The program's value at every row, written out rather than summed: the LogUp
// input layer is one of these per interaction per side.
//
// Reuses the round's walk with `half = 0` and `t = 0`, which makes `OP_VAR`
// read `lo` and extend it by nothing — the plain value at the row.
extern "C" __global__ void program_map_ext3(const uint64_t *const *__restrict__ d_factors,
                                            uint64_t num_rows,
                                            const uint64_t *__restrict__ d_nodes,
                                            uint64_t num_nodes,
                                            const uint64_t *__restrict__ d_consts,
                                            uint32_t root_slot, uint64_t *__restrict__ d_slots,
                                            uint64_t *__restrict__ out) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t num_threads = (uint64_t)gridDim.x * blockDim.x;
    uint64_t *slots = d_slots + tid;
    Fe zero = extension::zero();

    for (uint64_t row = tid; row < num_rows; row += num_threads) {
        Fe v = eval_program(d_nodes, num_nodes, d_consts, d_factors, row, 0, zero, slots,
                             num_threads, root_slot);
        uint64_t *at = out + row * EXT_DEGREE;
        extension::store(at, v);
    }
}

// Builds a table's factors out of its base columns: factor `slot` at row `j` is
// the column it reads, taken at its frame-step offset and lifted into the
// extension.
//
// `d_plan` is three u64 per committed factor — where its column starts inside
// `d_columns`, how far it is shifted (already reduced mod `rows`), and the slot
// it fills. The public factors are not here: they are in the extension already
// and are copied in as they are.
//
// The point of this kernel is that the columns are a third of what the factors
// are, so what crosses the bus is the trace and not its lift.
extern "C" __global__ void factors_from_columns_ext3(const uint64_t *__restrict__ d_columns,
                                                     const uint64_t *__restrict__ d_plan,
                                                     uint64_t num_plan, uint64_t rows,
                                                     uint64_t *__restrict__ out) {
    uint64_t total = num_plan * rows;
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < total;
         task += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t p = task / rows;
        uint64_t j = task - p * rows;
        uint64_t base = d_plan[p * 3 + 0];
        uint64_t shift = d_plan[p * 3 + 1];
        uint64_t slot = d_plan[p * 3 + 2];
        uint64_t k = j + shift;
        if (k >= rows) k -= rows;
        uint64_t *at = out + (slot * rows + j) * EXT_DEGREE;
        extension::store(at, extension::from_base(d_columns[base + k]));
    }
}

// Fills a range with one ext3 value — the padding interactions of an input
// layer, whose numerators vanish and whose denominators are one.
extern "C" __global__ void fill_ext3(uint64_t *__restrict__ dst, uint64_t count,
                                     const uint64_t *__restrict__ value) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    uint64_t *at = dst + j * EXT_DEGREE;
    extension::store(at, extension::load(value));
}

// Lifts a base-field table into the extension: `out[j] = {in[j], 0, 0}`.
extern "C" __global__ void mle_lift_base_ext3(const uint64_t *__restrict__ in, uint64_t count,
                                              uint64_t *__restrict__ out) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    uint64_t *at = out + j * EXT_DEGREE;
    extension::store(at, extension::from_base(in[j]));
}

// `dst[j] += scale · src[j]`, the shape a weight takes when a round adds the
// next claim to it.
extern "C" __global__ void add_scaled_ext3(uint64_t *__restrict__ dst,
                                           const uint64_t *__restrict__ src, uint64_t count,
                                           const uint64_t *__restrict__ scale) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    Fe term = extension::mul(load_ext(src + j * EXT_DEGREE), load_ext(scale));
    Fe sum = extension::add(load_ext(dst + j * EXT_DEGREE), term);
    uint64_t *at = dst + j * EXT_DEGREE;
    extension::store(at, sum);
}

// `dst[x] += Σ_j hi[j][x >> lo_bits] · lo[j][x mod 2^lo_bits]`: a weight
// gaining `points` scaled `eq` tables at once (the WHIR round form's shift
// claims), each split into its high half and its scaled low half. The halves
// are `points · 2^(n/2)` values against the weight's `2^n`, so they stay in
// cache; one thread an index, its row's high values a broadcast, its low
// values read in order. The sum per index runs over the points in order.
extern "C" __global__ void __launch_bounds__(1024) add_eq_tensor_ext3(uint64_t *__restrict__ dst,
                                              const uint64_t *__restrict__ hi,
                                              const uint64_t *__restrict__ lo, uint64_t count,
                                              uint64_t points, uint32_t lo_bits) {
    uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= count) return;
    uint64_t lo_len = 1ull << lo_bits;
    uint64_t hi_len = count >> lo_bits;
    uint64_t x_hi = x >> lo_bits;
    uint64_t x_lo = x & (lo_len - 1);
    Fe acc = load_ext(dst + x * EXT_DEGREE);
    for (uint64_t j = 0; j < points; ++j) {
        Fe h = load_ext(hi + (j * hi_len + x_hi) * EXT_DEGREE);
        Fe l = load_ext(lo + (j * lo_len + x_lo) * EXT_DEGREE);
        acc = extension::add(acc, extension::mul(h, l));
    }
    uint64_t *at = dst + x * EXT_DEGREE;
    extension::store(at, acc);
}

// `add_eq_tensor_ext3` for base-field high halves, by row tiles: `dst[x] +=
// Σ_j hi[j][x >> lo_bits] · lo[j][x mod 2^lo_bits]` with each `hi` a base
// value (the eq of a base point's high coordinates, unscaled) and each `lo` an
// ext3 value (the scaled low half), so a term is a base × ext3 product (three
// multiplications, not nine). One thread a low index and `rows` consecutive
// high rows: each `lo` value is read once for `rows` outputs, each `hi` value
// is the same across a warp (a broadcast). The sum per output runs over the
// points in order, as `add_eq_tensor_ext3`'s.
#define EQ_TENSOR_MAX_ROWS 8
extern "C" __global__ void add_eq_tensor_base_ext3(uint64_t *__restrict__ dst,
                                                   const uint64_t *__restrict__ hi,
                                                   const uint64_t *__restrict__ lo, uint64_t hi_len,
                                                   uint64_t points, uint32_t lo_bits, uint32_t rows) {
    uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t lo_len = 1ull << lo_bits;
    uint64_t tiles = (hi_len + rows - 1) / rows;
    if (t >= tiles * lo_len) return;
    uint64_t x_lo = t & (lo_len - 1);
    uint64_t row0 = (t >> lo_bits) * rows;
    uint32_t n = (uint32_t)((hi_len - row0) < rows ? (hi_len - row0) : rows);
    Fe acc[EQ_TENSOR_MAX_ROWS];
    for (uint32_t r = 0; r < n; ++r) acc[r] = load_ext(dst + (((row0 + r) << lo_bits) | x_lo) * EXT_DEGREE);
    for (uint64_t j = 0; j < points; ++j) {
        Fe l = load_ext(lo + (j * lo_len + x_lo) * EXT_DEGREE);
        const uint64_t *h = hi + j * hi_len + row0;
        for (uint32_t r = 0; r < n; ++r) acc[r] = extension::add(acc[r], extension::mul_base(l, h[r]));
    }
    for (uint32_t r = 0; r < n; ++r) {
        uint64_t *at = dst + (((row0 + r) << lo_bits) | x_lo) * EXT_DEGREE;
        extension::store(at, acc[r]);
    }
}

// One level of the eq table's doubling: `dst[j + half] = dst[j]·r` and
// `dst[j] = dst[j]·(1 − r)`, the halves disjoint so one thread owns both. The
// host seeds `dst[0]` and walks the variables back to front, which is what
// puts variable 0 in the high bit.
extern "C" __global__ void eq_expand_level_ext3(uint64_t *__restrict__ dst, uint64_t half,
                                                const uint64_t *__restrict__ r) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;
    Fe value = load_ext(dst + j * EXT_DEGREE);
    Fe challenge = load_ext(r);
    Fe hi = extension::mul(value, challenge);
    Fe lo = extension::sub(value, hi);
    uint64_t *at = dst + j * EXT_DEGREE;
    extension::store(at, lo);
    uint64_t *up = dst + (j + half) * EXT_DEGREE;
    extension::store(up, hi);
}

// A stacked polynomial's weight is one `eq` table per column, each in its own
// subcube. Building them one at a time is a launch per level per column —
// tens of thousands of launches for a hundred milliseconds of work — so these
// two do every column at once.
//
// The shares arrive sorted by variable count, descending, so the ones still
// doubling at level `l` are exactly the first `active` of them. Three u64 per
// share: where its subcube starts, how many variables it has, and where its
// point starts in `d_points`.

// Seeds every share's first cell with its scale. The table is a product over
// the variables, so one more factor at the start scales every cell.
extern "C" __global__ void eq_seed_shares_ext3(uint64_t *__restrict__ dst,
                                               const uint64_t *__restrict__ d_shares,
                                               const uint64_t *__restrict__ d_scales,
                                               uint64_t count) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint64_t *at = dst + d_shares[i * 3] * EXT_DEGREE;
    extension::store(at, extension::load(d_scales + i * EXT_DEGREE));
}

// One level of the doubling, for every share still doubling at it. The body is
// `eq_expand_level_ext3`'s, with the share's own coordinate and subcube.
extern "C" __global__ void eq_expand_level_shares_ext3(uint64_t *__restrict__ dst,
                                                       const uint64_t *__restrict__ d_shares,
                                                       const uint64_t *__restrict__ d_points,
                                                       uint64_t active, uint64_t level) {
    uint64_t filled = (uint64_t)1 << level;
    uint64_t total = active * filled;
    for (uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t s = t >> level;
        uint64_t j = t & (filled - 1);
        uint64_t offset = d_shares[s * 3 + 0];
        uint64_t vars = d_shares[s * 3 + 1];
        uint64_t point_at = d_shares[s * 3 + 2];

        uint64_t *cube = dst + offset * EXT_DEGREE;
        // Variables go back to front, which is what leaves variable 0 in the
        // high bit.
        Fe challenge = load_ext(d_points + (point_at + vars - 1 - level) * EXT_DEGREE);
        Fe value = load_ext(cube + j * EXT_DEGREE);
        Fe hi = extension::mul(value, challenge);
        Fe lo = extension::sub(value, hi);
        uint64_t *at = cube + j * EXT_DEGREE;
        extension::store(at, lo);
        uint64_t *up = cube + (j + filled) * EXT_DEGREE;
        extension::store(up, hi);
    }
}

// One level of the fraction tree: `p' = p_lo·q_hi + p_hi·q_lo`, `q' = q_lo·q_hi`
// over the halves of the layer below. Out of place — the halves are read by
// threads that write the level above.
extern "C" __global__ void __launch_bounds__(1024) fraction_fold_ext3(const uint64_t *__restrict__ p,
                                              const uint64_t *__restrict__ q, uint64_t half,
                                              uint64_t *__restrict__ p_out,
                                              uint64_t *__restrict__ q_out) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;
    Fe p_lo = load_ext(p + j * EXT_DEGREE);
    Fe p_hi = load_ext(p + (j + half) * EXT_DEGREE);
    Fe q_lo = load_ext(q + j * EXT_DEGREE);
    Fe q_hi = load_ext(q + (j + half) * EXT_DEGREE);
    Fe numerator = extension::add(extension::mul(p_lo, q_hi), extension::mul(p_hi, q_lo));
    Fe denominator = extension::mul(q_lo, q_hi);
    uint64_t *at = p_out + j * EXT_DEGREE;
    extension::store(at, numerator);
    uint64_t *down = q_out + j * EXT_DEGREE;
    extension::store(down, denominator);
}

// Two levels of the fraction tree in one pass: the level above `p`/`q` (`half` cells, into
// `p_mid`/`q_mid`) and the one above that (`half / 2` cells, into `p_out`/`q_out`). Thread `i` reads
// the four cells `i`, `i + half/2`, `i + half` and `i + 3·half/2` below, writes the two middle
// cells `i` and `i + half/2`, and folds them into cell `i` above — so the middle level is written
// once and never read back. The same values as two `fraction_fold_ext3` launches.
__device__ __forceinline__ void fraction_pair(const Fe &p_lo, const Fe &p_hi, const Fe &q_lo,
                                              const Fe &q_hi, Fe &p_up, Fe &q_up) {
    p_up = extension::add(extension::mul(p_lo, q_hi), extension::mul(p_hi, q_lo));
    q_up = extension::mul(q_lo, q_hi);
}

__device__ __forceinline__ void store_ext(uint64_t *at, const Fe &v) {
    extension::store(at, v);
}

extern "C" __global__ __launch_bounds__(256) void fraction_fold2_ext3(
    const uint64_t *__restrict__ p, const uint64_t *__restrict__ q, uint64_t half,
    uint64_t *__restrict__ p_mid, uint64_t *__restrict__ q_mid,
    uint64_t *__restrict__ p_out, uint64_t *__restrict__ q_out, uint32_t fault, uint64_t real) {
    uint64_t quarter = half / 2;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= quarter) return;
    uint64_t hi = i + half;
    uint64_t hi_b = hi + quarter;
    bool live_a = !real || hi < real;
    bool live_b = !real || hi_b < real;
    Fe pa, qa, pb, qb;
    fraction_pair(load_ext(p + i * EXT_DEGREE), live_a ? load_ext(p + hi * EXT_DEGREE) : extension::zero(),
                  load_ext(q + i * EXT_DEGREE), live_a ? load_ext(q + hi * EXT_DEGREE) : extension::one(), pa, qa);
    fraction_pair(load_ext(p + (i + quarter) * EXT_DEGREE), live_b ? load_ext(p + hi_b * EXT_DEGREE) : extension::zero(),
                  load_ext(q + (i + quarter) * EXT_DEGREE), live_b ? load_ext(q + hi_b * EXT_DEGREE) : extension::one(),
                  pb, qb);
    if (p_mid) {
        store_ext(p_mid + i * EXT_DEGREE, pa);
        store_ext(q_mid + i * EXT_DEGREE, qa);
        store_ext(p_mid + (i + quarter) * EXT_DEGREE, pb);
        store_ext(q_mid + (i + quarter) * EXT_DEGREE, qb);
    }
    Fe pu, qu;
    fraction_pair(pa, pb, qa, qb, pu, qu);
    // ⛔ A negative control's fault only: the upper cell off by one.
    if (fault) pu = extension::add(pu, extension::one());
    store_ext(p_out + i * EXT_DEGREE, pu);
    store_ext(q_out + i * EXT_DEGREE, qu);
}

// The same, for a layer whose upper half runs out: the interactions are padded
// up to a power of two with the fraction 0/1, and a fraction nobody wrote is
// one nobody has to store. The lower half is always there — the padding is
// less than half the cube, because the count is rounded *up* to the power of
// two above it.
extern "C" __global__ void __launch_bounds__(1024) fraction_fold_padded_ext3(const uint64_t *__restrict__ p,
                                                     const uint64_t *__restrict__ q, uint64_t half,
                                                     uint64_t real,
                                                     uint64_t *__restrict__ p_out,
                                                     uint64_t *__restrict__ q_out) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;
    Fe p_lo = load_ext(p + j * EXT_DEGREE);
    Fe q_lo = load_ext(q + j * EXT_DEGREE);
    uint64_t hi = j + half;
    Fe p_hi = extension::zero();
    Fe q_hi = extension::one();
    if (hi < real) {
        p_hi = load_ext(p + hi * EXT_DEGREE);
        q_hi = load_ext(q + hi * EXT_DEGREE);
    }
    Fe numerator = extension::add(extension::mul(p_lo, q_hi), extension::mul(p_hi, q_lo));
    Fe denominator = extension::mul(q_lo, q_hi);
    uint64_t *at = p_out + j * EXT_DEGREE;
    extension::store(at, numerator);
    uint64_t *down = q_out + j * EXT_DEGREE;
    extension::store(down, denominator);
}

// The first fold of a base-field table, which lifts it:
//   out[j] = in[j] + r·(in[j + half] − in[j])
// with `in` base and `out` ext3. Later folds stay in the extension and go
// through `sumcheck_fold_ext3` with a single factor.
extern "C" __global__ void mle_fold_base_ext3(const uint64_t *__restrict__ in, uint64_t half,
                                              const uint64_t *__restrict__ r,
                                              uint64_t *__restrict__ out) {
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;
    uint64_t lo = in[j];
    uint64_t delta = goldilocks::sub(in[j + half], lo);
    // `delta·r` with `delta` in the base field, then `lo +` it: the mixed-field
    // shortcuts, bit-identical to the full ext3 ops on the embedding.
    Fe scaled = extension::mul_base(extension::load(r), delta);
    uint64_t *at = out + j * EXT_DEGREE;
    extension::store(at, extension::add_base(scaled, lo));
}

// The same for many base tables at once, laid out end to end: one thread per
// (table, index) pair, and the output is one ext3 half per table in the same
// order. Everything above this level is ext3, so the folds that follow are the
// ordinary ones over a list of factors.
extern "C" __global__ void mle_fold_base_ext3_many(const uint64_t *__restrict__ in, uint64_t half,
                                                   uint64_t num_tables,
                                                   const uint64_t *__restrict__ r,
                                                   uint64_t *__restrict__ out) {
    uint64_t total = half * num_tables;
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < total;
         task += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t table = task / half;
        uint64_t j = task - table * half;
        const uint64_t *src = in + table * half * 2;
        uint64_t lo = src[j];
        uint64_t delta = goldilocks::sub(src[j + half], lo);
        Fe scaled = extension::mul_base(extension::load(r), delta);
        uint64_t *at = out + task * EXT_DEGREE;
        extension::store(at, extension::add_base(scaled, lo));
    }
}

// Many base columns' values at ONE point, each column read once:
//
//   value_k = Σ_row column_k[row] · eq(p, row),
//   eq(p, row) = hi[row >> lo_bits] · lo[row & (2^lo_bits − 1)]
//
// with `hi` and `lo` the point's `eq` table in two halves (its first and its
// last `lo_bits` coordinates, the first variable the high bit), a few KiB each
// instead of the table. The columns are base-field, laid end to end, `rows`
// each. Block `(b, k)` takes column `k` and every `gridDim.x`-th hi row from
// `b`: a thread sums its lo slots of one hi row against `lo` — base × ext3,
// three products a value — and scales that by the row's `hi` once. One
// partial per (column, block), in `sum_partials_ext3`'s layout with the
// columns as its rows. A commit-time out-of-domain answer's column values
// (`multilinear::stacked_eval::ood_claims`): a pass over the columns at the
// bandwidth of their base words, where a fold writes and reads back an ext3
// half at every level.
extern "C" __global__ void eq_dot_base_ext3_many(const uint64_t *__restrict__ columns,
                                                  uint64_t rows, uint32_t lo_bits,
                                                  const uint64_t *__restrict__ hi,
                                                  const uint64_t *__restrict__ lo,
                                                  uint64_t *__restrict__ d_partials) {
    const uint64_t *column = columns + (uint64_t)blockIdx.y * rows;
    uint64_t lo_len = (uint64_t)1 << lo_bits;
    uint64_t his = rows >> lo_bits;
    Fe acc = extension::zero();
    for (uint64_t h = blockIdx.x; h < his; h += gridDim.x) {
        const uint64_t *row = column + (h << lo_bits);
        Fe s = extension::zero();
        for (uint64_t l = threadIdx.x; l < lo_len; l += blockDim.x) {
            s = extension::add(s, extension::mul_base(load_ext(lo + l * EXT_DEGREE), row[l]));
        }
        acc = extension::add(acc, extension::mul(s, load_ext(hi + h * EXT_DEGREE)));
    }
    extern __shared__ uint64_t shared[];
    extension::store(shared + threadIdx.x * EXT_DEGREE, acc);
    __syncthreads();
    for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            Fe sum = extension::add(load_ext(shared + threadIdx.x * EXT_DEGREE),
                                load_ext(shared + (threadIdx.x + width) * EXT_DEGREE));
            extension::store(shared + threadIdx.x * EXT_DEGREE, sum);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint64_t *at = d_partials + ((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * EXT_DEGREE;
        extension::store(at, extension::load(shared));
    }
}

// The claim reduce's batched column for one offset, out of the block's resident
// columns: `out[row] = Σ_m weight[m]·column[member[m]][row]`. The columns are
// base-field and laid end to end, `rows` each, from the start of the table's run;
// `members` is each term's column in that run and `weights` its ext3 weight.
//
// One thread per row, looping over the members: the threads of a warp read one
// column's consecutive rows, and every thread reads the same weight. The sum is
// the host's (`claim_reduce::batched_column`) term for term — base × ext3 is the
// componentwise product either way — in a different order, which a field does
// not see.
extern "C" __global__ void batched_column_ext3(const uint64_t *__restrict__ columns,
                                               uint64_t rows,
                                               const uint64_t *__restrict__ members,
                                               const uint64_t *__restrict__ weights,
                                               uint64_t num_members,
                                               uint64_t *__restrict__ out) {
    for (uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += (uint64_t)gridDim.x * blockDim.x) {
        Fe acc = extension::zero();
        for (uint64_t m = 0; m < num_members; ++m) {
            uint64_t value = columns[members[m] * rows + row];
            acc = extension::add(acc, extension::mul_base(load_ext(weights + m * EXT_DEGREE), value));
        }
        uint64_t *at = out + row * EXT_DEGREE;
        extension::store(at, acc);
    }
}

// A session's end, read back in one copy: factor `k`'s first `cells` ext3
// values — what the folds left of it, at its own base — gathered to
// `out[k·cells·3 ..]`. One thread per u64, so a warp reads one factor's
// consecutive words and writes consecutive words.
extern "C" __global__ void gather_factor_heads_ext3(uint64_t *const *__restrict__ d_factors,
                                                    uint64_t width, uint64_t cells,
                                                    uint64_t *__restrict__ out) {
    uint64_t span = cells * EXT_DEGREE;
    uint64_t total = width * span;
    for (uint64_t word = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; word < total;
         word += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t k = word / span;
        out[word] = d_factors[k][word - k * span];
    }
}

// Binds the round's variable: `f(j) <- f(j) + r·(f(j + half) − f(j))` for every
// factor, halving the cube. One thread per (factor, index) pair.
extern "C" __global__ void sumcheck_fold_ext3(uint64_t *const *__restrict__ d_factors,
                                              uint64_t half, uint64_t width,
                                              const uint64_t *__restrict__ d_r) {
    uint64_t total = width * half;
    Fe r = load_ext(d_r);
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < total;
         task += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t k = task / half;
        uint64_t j = task - k * half;
        uint64_t *column = d_factors[k];
        Fe lo = load_ext(column + j * EXT_DEGREE);
        Fe hi = load_ext(column + (j + half) * EXT_DEGREE);
        Fe v = extension::add(lo, extension::mul(r, extension::sub(hi, lo)));
        extension::store(column + j * EXT_DEGREE, v);
    }
}

// ── the fused zerocheck ──────────────────────────────────────────────────────
//
// A table's zerocheck batch is `eq(r,x)·C(x) + eq(ρ,x)·L(x)`, `C = Σ β_i·sel_i·root_i`
// the constraint part and `L` the bus's two rules as one affine column
// (`multilinear::fused`, the host reference these kernels are checked against).
// Rounds 0 and 1 come from one base-field pass over the 4-row groups
// `(a, b, x'')` — rows `a·2q + b·q + x''`, `q` a quarter of the cube — on the
// grid `{0..d}²` (`zc_grid01`, `zc_bus_u`); the factors are then folded by both
// challenges at once into a quarter-size ext3 buffer (`zc_fold2`), `L` is built
// there (`zc_bus_column`), and the later rounds walk `C` alone at the integer
// nodes `{0, 2..d}` under split `eq` weights (`zc_round_gruen`).
//
// The constraint program is the table's base DAG with one extra op, `ACC`:
// `acc += β[res]·(value[a]·factor[b])` (`b == NO_SELECTOR`: no factor), placed
// right after each root — so the roots are summed as they are made and never
// held to the end. Op tags and the packing MUST stay in sync with
// `crypto/multilinear/src/gpu_fused.rs`.

#define OP_ACC 6u
#define NO_SELECTOR 0xFFFFFFFFu

// A factor's value on the grid point `(a, b)` of group `x`, from its four rows
// — base limbs of the lifted ext3 factor (`stride` 3), whose upper limbs are
// zero before the first fold (the base-field precondition), or the base column
// itself (`stride` 1: no lift). Bilinear, exact.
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

// One thread per (group, grid point): `gridDim.y` is the point count and each
// block owns one point. `T(a, b) = Σ_x eq_r[x]·C(a, b, x)` summed per block
// into `d_partials[(point·gridDim.x + block)·3]`. A corner (`a, b < 2`) is on
// the list only when the corners are checked or kept. Checked
// (`keep_corners == 0`): its `C` must be zero on every row, the first row that
// is not is kept in `d_violation` (atomicMin), and it adds nothing to `T`.
// Kept (`keep_corners == 1`, random columns in a test): it adds to `T` like
// any point.
extern "C" __global__ __launch_bounds__(256) void zc_grid01(
    const uint64_t *const *__restrict__ d_factors, uint64_t q,
    const uint64_t *__restrict__ d_nodes, uint64_t num_nodes,
    const uint64_t *__restrict__ d_consts, const uint64_t *__restrict__ d_betas,
    const uint64_t *__restrict__ d_points, const uint64_t *__restrict__ d_eq_r,
    uint64_t *__restrict__ d_slots, uint64_t *__restrict__ d_partials,
    unsigned long long *__restrict__ d_violation, uint32_t keep_corners, uint64_t stride) {
    uint64_t tid = ((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t num_threads = (uint64_t)gridDim.x * gridDim.y * blockDim.x;
    uint64_t *slots = d_slots + tid;
    uint64_t point = d_points[blockIdx.y];
    uint64_t a = point & 0xFFFFFFFFull;
    uint64_t b = point >> 32;
    bool corner = a < 2 && b < 2;

    Fe t_acc = extension::zero();
    for (uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; x < q;
         x += (uint64_t)gridDim.x * blockDim.x) {
        Fe c = extension::zero();
        for (uint64_t i = 0; i < num_nodes; i++) {
            Node nd = load_node(d_nodes, i);
            uint64_t *out = slots + (uint64_t)nd.res * num_threads;
            switch (nd.op) {
            case OP_VAR:
                *out = grid_value(d_factors[nd.a], x, q, a, b, stride);
                break;
            case OP_FIXED:
                *out = d_consts[nd.a];
                break;
            case OP_ADD:
                *out = goldilocks::add(slots[(uint64_t)nd.a * num_threads],
                                       slots[(uint64_t)nd.b * num_threads]);
                break;
            case OP_SUB:
                *out = goldilocks::sub(slots[(uint64_t)nd.a * num_threads],
                                       slots[(uint64_t)nd.b * num_threads]);
                break;
            case OP_MUL:
                *out = goldilocks::mul(slots[(uint64_t)nd.a * num_threads],
                                       slots[(uint64_t)nd.b * num_threads]);
                break;
            case OP_NEG:
                *out = goldilocks::neg(slots[(uint64_t)nd.a * num_threads]);
                break;
            case OP_ACC: {
                uint64_t v = slots[(uint64_t)nd.a * num_threads];
                if (nd.b != NO_SELECTOR) {
                    v = goldilocks::mul(v, grid_value(d_factors[nd.b], x, q, a, b, stride));
                }
                c = extension::add(c, extension::mul_base(load_ext(d_betas + (uint64_t)nd.res * EXT_DEGREE), v));
                break;
            }
            default:
                break;
            }
        }
        if (corner && !keep_corners) {
            Fe k = extension::canonical(c);
            if (extension::has_nonzero_limb(k)) {
                atomicMin(d_violation, (unsigned long long)(a * 2 * q + b * q + x));
            }
            continue;
        }
        t_acc = extension::add(t_acc, extension::mul(load_ext(d_eq_r + x * EXT_DEGREE), c));
    }

    extern __shared__ uint64_t shared[];
    extension::store(shared + threadIdx.x * EXT_DEGREE, t_acc);
    __syncthreads();
    for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            Fe sum = extension::add(load_ext(shared + threadIdx.x * EXT_DEGREE),
                                load_ext(shared + (threadIdx.x + width) * EXT_DEGREE));
            extension::store(shared + threadIdx.x * EXT_DEGREE, sum);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint64_t at = ((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * EXT_DEGREE;
        extension::store(d_partials + at, extension::load(shared));
    }
}

// The bus kernels' block: 32 rows (groups) × `blockDim.x / 32` chunks of the
// terms. Thread `(r, c) = (threadIdx.x % 32, threadIdx.x / 32)` sums the terms
// `k ≡ c (mod chunks)` of row `base + r`, so a warp reads 32 consecutive rows of
// one column and a row's terms are spread over `chunks` warps instead of one
// thread walking them all (a KECCAK_RND table's local bus has well over a
// thousand). The block adds a row's chunks in shared memory. Field addition is
// exact, so the sums are the one-thread-a-row sums.
#define BUS_ROWS 32u

// Warp 0's lanes' sums `u[0..4]` added into the block's four partials at
// `d_partials[(bc·gridDim.x + block)·3]`. `shared` holds `32·12` u64.
__device__ __forceinline__ void bus_block_partials(const Fe u[4], uint64_t *shared,
                                                   uint64_t *__restrict__ d_partials) {
    const uint32_t r = threadIdx.x % BUS_ROWS;
    if (threadIdx.x < BUS_ROWS) {
        for (uint32_t bc = 0; bc < 4; bc++) {
            extension::store(shared + r * (4 * EXT_DEGREE) + bc * EXT_DEGREE, u[bc]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (uint32_t bc = 0; bc < 4; bc++) {
            Fe sum = extension::zero();
            for (uint32_t row = 0; row < BUS_ROWS; row++) {
                sum = extension::add(sum, load_ext(shared + row * (4 * EXT_DEGREE) + bc * EXT_DEGREE));
            }
            uint64_t at = ((uint64_t)bc * gridDim.x + blockIdx.x) * EXT_DEGREE;
            extension::store(d_partials + at, sum);
        }
    }
}

// `U(b, c) = Σ_x eq_rho[x]·L(b, c, x)` for `(b, c) ∈ {0,1}²`, `L = a₀ + Σ a_k·f_k`
// from each term's four base rows, over the bus block (`BUS_ROWS`). With
// `d_l0`, each row's `L0 = a₀ + Σ a_k·f_k` is kept at `(x + bc·q)·3` too. The
// block's four sums go to `d_partials[(bc·gridDim.x + block)·3]`, `bc = 2b + c`.
// `shared` holds `blockDim.x·12` u64.
__device__ __forceinline__ void bus_u_rows(
    const uint64_t *const *__restrict__ d_factors, uint64_t q,
    const uint32_t *__restrict__ d_term_slots, const uint64_t *__restrict__ d_term_coeffs,
    uint64_t num_terms, const uint64_t *__restrict__ d_constant,
    const uint64_t *__restrict__ d_eq_rho, uint64_t *__restrict__ d_partials, uint64_t stride,
    uint64_t *__restrict__ d_l0) {
    extern __shared__ uint64_t shared[];
    const uint32_t r = threadIdx.x % BUS_ROWS;
    const uint32_t c = threadIdx.x / BUS_ROWS;
    const uint32_t chunks = blockDim.x / BUS_ROWS;
    const Fe a0 = load_ext(d_constant);
    Fe u[4] = {extension::zero(), extension::zero(), extension::zero(), extension::zero()};
    // `base` is the block's, so every thread takes every turn of the loop.
    for (uint64_t base = (uint64_t)blockIdx.x * BUS_ROWS; base < q;
         base += (uint64_t)gridDim.x * BUS_ROWS) {
        const uint64_t x = base + r;
        Fe l[4] = {extension::zero(), extension::zero(), extension::zero(), extension::zero()};
        if (x < q) {
#pragma unroll 4
            for (uint64_t k = c; k < num_terms; k += chunks) {
                const uint64_t *column = d_factors[d_term_slots[k]];
                Fe coeff = load_ext(d_term_coeffs + k * EXT_DEGREE);
                for (uint32_t bc = 0; bc < 4; bc++) {
                    l[bc] = extension::add(l[bc], extension::mul_base(coeff, column[(x + bc * q) * stride]));
                }
            }
        }
        uint64_t *mine = shared + (uint64_t)threadIdx.x * (4 * EXT_DEGREE);
        for (uint32_t bc = 0; bc < 4; bc++) {
            extension::store(mine + bc * EXT_DEGREE, l[bc]);
        }
        __syncthreads();
        if (c == 0 && x < q) {
            Fe row[4] = {a0, a0, a0, a0};
            for (uint32_t cc = 0; cc < chunks; cc++) {
                const uint64_t *theirs = shared + (uint64_t)(cc * BUS_ROWS + r) * (4 * EXT_DEGREE);
                for (uint32_t bc = 0; bc < 4; bc++) {
                    row[bc] = extension::add(row[bc], load_ext(theirs + bc * EXT_DEGREE));
                }
            }
            Fe w = load_ext(d_eq_rho + x * EXT_DEGREE);
            for (uint32_t bc = 0; bc < 4; bc++) {
                u[bc] = extension::add(u[bc], extension::mul(w, row[bc]));
                if (d_l0 != nullptr) {
                    uint64_t *at = d_l0 + (x + bc * q) * EXT_DEGREE;
                    extension::store(at, row[bc]);
                }
            }
        }
        __syncthreads();
    }
    bus_block_partials(u, shared, d_partials);
}

extern "C" __global__ __launch_bounds__(256) void zc_bus_u(
    const uint64_t *const *__restrict__ d_factors, uint64_t q,
    const uint32_t *__restrict__ d_term_slots, const uint64_t *__restrict__ d_term_coeffs,
    uint64_t num_terms, const uint64_t *__restrict__ d_constant,
    const uint64_t *__restrict__ d_eq_rho, uint64_t *__restrict__ d_partials, uint64_t stride) {
    bus_u_rows(d_factors, q, d_term_slots, d_term_coeffs, num_terms, d_constant, d_eq_rho,
               d_partials, stride, nullptr);
}

// Both folds at once, base to ext3: `out_k[x] = Σ_{a,b} w[2a+b]·f_k(a, b, x)` over
// the four rows of each group, into factor `k`'s quarter-size slab of `out`.
// One thread per (factor, group).
extern "C" __global__ void zc_fold2(const uint64_t *const *__restrict__ d_factors, uint64_t q,
                                    uint64_t width, const uint64_t *__restrict__ d_w,
                                    uint64_t *__restrict__ out, uint64_t stride) {
    Fe w0 = load_ext(d_w), w1 = load_ext(d_w + EXT_DEGREE), w2 = load_ext(d_w + 2 * EXT_DEGREE),
        w3 = load_ext(d_w + 3 * EXT_DEGREE);
    uint64_t total = width * q;
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < total;
         task += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t k = task / q;
        uint64_t x = task - k * q;
        const uint64_t *column = d_factors[k];
        Fe v = extension::mul_base(w0, column[x * stride]);
        v = extension::add(v, extension::mul_base(w1, column[(x + q) * stride]));
        v = extension::add(v, extension::mul_base(w2, column[(x + 2 * q) * stride]));
        v = extension::add(v, extension::mul_base(w3, column[(x + 3 * q) * stride]));
        uint64_t *at = out + task * EXT_DEGREE;
        extension::store(at, v);
    }
}

// `L[x] = a₀ + Σ a_k·F_k[x]` over the folded (ext3) factors, over the bus block
// (`BUS_ROWS`). `shared` holds `blockDim.x·3` u64.
extern "C" __global__ __launch_bounds__(256) void zc_bus_column(
    const uint64_t *const *__restrict__ d_factors, uint64_t rows,
    const uint32_t *__restrict__ d_term_slots, const uint64_t *__restrict__ d_term_coeffs,
    uint64_t num_terms, const uint64_t *__restrict__ d_constant, uint64_t *__restrict__ out) {
    extern __shared__ uint64_t shared[];
    const uint32_t r = threadIdx.x % BUS_ROWS;
    const uint32_t c = threadIdx.x / BUS_ROWS;
    const uint32_t chunks = blockDim.x / BUS_ROWS;
    const Fe a0 = load_ext(d_constant);
    for (uint64_t base = (uint64_t)blockIdx.x * BUS_ROWS; base < rows;
         base += (uint64_t)gridDim.x * BUS_ROWS) {
        const uint64_t x = base + r;
        Fe acc = extension::zero();
        if (x < rows) {
#pragma unroll 4
            for (uint64_t k = c; k < num_terms; k += chunks) {
                acc = extension::add(acc, extension::mul(load_ext(d_term_coeffs + k * EXT_DEGREE),
                                               load_ext(d_factors[d_term_slots[k]] + x * EXT_DEGREE)));
            }
        }
        extension::store(shared + threadIdx.x * EXT_DEGREE, acc);
        __syncthreads();
        if (c == 0 && x < rows) {
            Fe row = a0;
            for (uint32_t cc = 0; cc < chunks; cc++) {
                row = extension::add(row, load_ext(shared + (uint64_t)(cc * BUS_ROWS + r) * EXT_DEGREE));
            }
            uint64_t *at = out + x * EXT_DEGREE;
            extension::store(at, row);
        }
        __syncthreads();
    }
}

// `zc_bus_u_store`: `zc_bus_u`, and each row's `L0 = a₀ + Σ a_k·f_k` kept in `d_l0` at
// `(x + bc·q)·3`, the row the factors index. Folding `L0` by the round-0 and round-1 challenges
// gives `L` over the quarter exactly (the weights sum to one), so `zc_bus_column` is not needed.
extern "C" __global__ __launch_bounds__(256) void zc_bus_u_store(
    const uint64_t *const *__restrict__ d_factors, uint64_t q,
    const uint32_t *__restrict__ d_term_slots, const uint64_t *__restrict__ d_term_coeffs,
    uint64_t num_terms, const uint64_t *__restrict__ d_constant,
    const uint64_t *__restrict__ d_eq_rho, uint64_t *__restrict__ d_partials, uint64_t stride,
    uint64_t *__restrict__ d_l0) {
    bus_u_rows(d_factors, q, d_term_slots, d_term_coeffs, num_terms, d_constant, d_eq_rho,
               d_partials, stride, d_l0);
}

// `eq(a_{>j+1}, ·)` from `eq(a_{>j}, ·)` in place: `t[x] += t[x + half]`.
extern "C" __global__ void zc_halve(uint64_t *__restrict__ table, uint64_t half) {
    for (uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; x < half;
         x += (uint64_t)gridDim.x * blockDim.x) {
        Fe v = extension::add(load_ext(table + x * EXT_DEGREE), load_ext(table + (x + half) * EXT_DEGREE));
        extension::store(table + x * EXT_DEGREE, v);
    }
}

// A later round, with integer nodes: `gridDim.y` is `num_a + 2` and each block owns
// one of them. Block row `y < num_a` sums `eq_r[j]·C(j, node[y])`, every factor
// read at the integer node `k = node[y]` as `lo + k·(hi − lo)` (`lo` itself at
// `k = 0`); row `num_a + b` sums `eq_rho[j]·L[j + b·half]`. The per-block sums go
// to `d_partials[(y·gridDim.x + block)·3]`.
extern "C" __global__ __launch_bounds__(256, 2) void zc_round_gruen(
    const uint64_t *const *__restrict__ d_factors, uint64_t half,
    const uint64_t *__restrict__ d_nodes, uint64_t num_nodes,
    const uint64_t *__restrict__ d_consts, const uint64_t *__restrict__ d_betas,
    const uint32_t *__restrict__ d_node_ints, uint32_t num_a,
    const uint64_t *__restrict__ d_eq_r, const uint64_t *__restrict__ d_eq_rho,
    const uint64_t *__restrict__ d_l, uint64_t *__restrict__ d_slots,
    uint64_t *__restrict__ d_partials) {
    uint64_t tid = ((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t num_threads = (uint64_t)gridDim.x * gridDim.y * blockDim.x;
    uint64_t *slots = d_slots + tid;
    uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t step = (uint64_t)gridDim.x * blockDim.x;

    Fe acc = extension::zero();
    if (blockIdx.y < num_a) {
        uint64_t k = d_node_ints[blockIdx.y];
        for (uint64_t j = start; j < half; j += step) {
            Fe c = extension::zero();
            for (uint64_t i = 0; i < num_nodes; i++) {
                Node nd = load_node(d_nodes, i);
                switch (nd.op) {
                case OP_VAR: {
                    const uint64_t *column = d_factors[nd.a];
                    Fe lo = load_ext(column + j * EXT_DEGREE);
                    Fe v = lo;
                    if (k) {
                        Fe hi = load_ext(column + (j + half) * EXT_DEGREE);
                        v = extension::add(lo, extension::mul_base(extension::sub(hi, lo), k));
                    }
                    store_slot(slots, num_threads, nd.res, v);
                    break;
                }
                case OP_FIXED:
                    store_slot(slots, num_threads, nd.res, load_ext(d_consts + (uint64_t)nd.a * EXT_DEGREE));
                    break;
                case OP_ADD:
                    store_slot(slots, num_threads, nd.res,
                               extension::add(load_slot(slots, num_threads, nd.a),
                                         load_slot(slots, num_threads, nd.b)));
                    break;
                case OP_SUB:
                    store_slot(slots, num_threads, nd.res,
                               extension::sub(load_slot(slots, num_threads, nd.a),
                                         load_slot(slots, num_threads, nd.b)));
                    break;
                case OP_MUL:
                    store_slot(slots, num_threads, nd.res,
                               extension::mul(load_slot(slots, num_threads, nd.a),
                                         load_slot(slots, num_threads, nd.b)));
                    break;
                case OP_NEG:
                    store_slot(slots, num_threads, nd.res,
                               extension::neg(load_slot(slots, num_threads, nd.a)));
                    break;
                case OP_ACC: {
                    Fe v = load_slot(slots, num_threads, nd.a);
                    if (nd.b != NO_SELECTOR) {
                        const uint64_t *column = d_factors[nd.b];
                        Fe lo = load_ext(column + j * EXT_DEGREE);
                        Fe s = lo;
                        if (k) {
                            Fe hi = load_ext(column + (j + half) * EXT_DEGREE);
                            s = extension::add(lo, extension::mul_base(extension::sub(hi, lo), k));
                        }
                        v = extension::mul(v, s);
                    }
                    c = extension::add(c, extension::mul(load_ext(d_betas + (uint64_t)nd.res * EXT_DEGREE), v));
                    break;
                }
                default:
                    break;
                }
            }
            acc = extension::add(acc, extension::mul(load_ext(d_eq_r + j * EXT_DEGREE), c));
        }
    } else {
        uint64_t b = blockIdx.y - num_a;
        for (uint64_t j = start; j < half; j += step) {
            acc = extension::add(acc, extension::mul(load_ext(d_eq_rho + j * EXT_DEGREE),
                                           load_ext(d_l + (j + b * half) * EXT_DEGREE)));
        }
    }

    extern __shared__ uint64_t shared[];
    extension::store(shared + threadIdx.x * EXT_DEGREE, acc);
    __syncthreads();
    for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            Fe sum = extension::add(load_ext(shared + threadIdx.x * EXT_DEGREE),
                                load_ext(shared + (threadIdx.x + width) * EXT_DEGREE));
            extension::store(shared + threadIdx.x * EXT_DEGREE, sum);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint64_t at = ((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * EXT_DEGREE;
        extension::store(d_partials + at, extension::load(shared));
    }
}

// ── a GKR layer's rounds with Gruen's split (`crate::gkr::GruenLayer`) ─────────────
//
// The layer relation is `eq(u, x)·h(x)`, `h = p_lo·q_hi + p_hi·q_lo + λ·q_lo·q_hi`, over `m`
// variables. Round `j` needs only `H(t) = Σ_{x'} eq(u_{>j}, x')·h(s_{<j}, t, x')` at two nodes: the
// host puts `eq(u_{≤j})` back in and takes the third value from the claim. The weight is never a
// table the size of the layer: the last `L` variables' `eq` (`e_lo`, the host tail's) times the
// variables still to bind on the card (`e_hi`, one level per round), both built once a layer.

// Every `eq` level a layer's device rounds read, from its point `u` (`J + L` ext3 values): first
// `eq(u_{J..m−1}, ·)` over `2^L` cells, then for `j = 0..J−1` the level `eq(u_{j+1..J−1}, ·)` over
// `2^{J−1−j}` cells, level `j` at `2^L + 2^J − 2^{J−j}`. Variable `first` sits in the high bit, the
// indexing every table here folds on. One thread per cell, each a product of its bits' factors.
extern "C" __global__ void gkr_eq_levels_ext3(const uint64_t *__restrict__ point, uint32_t low,
                                              uint32_t rounds,
                                              uint64_t *__restrict__ out) {
    uint64_t lo_cells = (uint64_t)1 << low;
    uint64_t total = lo_cells + ((uint64_t)1 << rounds) - 1;
    for (uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t first, bits;
        uint64_t index;
        if (t < lo_cells) {
            first = rounds;
            bits = low;
            index = t;
        } else {
            uint64_t r = t - lo_cells;
            uint32_t j = 0;
            while (r >= ((uint64_t)1 << (rounds - 1 - j))) {
                r -= (uint64_t)1 << (rounds - 1 - j);
                j++;
            }
            first = j + 1;
            bits = rounds - 1 - j;
            index = r;
        }
        Fe acc = extension::one();
        for (uint32_t i = 0; i < bits; i++) {
            Fe u = load_ext(point + (uint64_t)(first + i) * EXT_DEGREE);
            bool set = (index >> (bits - 1 - i)) & 1;
            acc = extension::mul(acc, set ? u : extension::sub(extension::one(), u));
        }
        uint64_t *at = out + t * EXT_DEGREE;
        extension::store(at, acc);
    }
}

// `h` at one node, from the four halves' values there.
__device__ __forceinline__ Fe gkr_h(const Fe &a, const Fe &b, const Fe &c, const Fe &d,
                                     const Fe &lambda) {
    Fe cd = extension::mul(c, d);
    return extension::add(extension::add(extension::mul(a, d), extension::mul(b, c)), extension::mul(lambda, cd));
}

// An input layer kept without its padding (`crate::gkr::DeviceFractionTree::from_truncated_input`):
// the upper halves `p_hi` and `q_hi` (factors 1 and 3) hold only their first `stored` cells, and
// every cell from there on is the padding's fraction — `0` in `p`, `1` in `q`. The padding is the
// tail of the layer (the interaction slot is the high bits of a cell's index, and fewer than half
// the slots are padding), so it lies in the upper halves only, as one run to their end. A fold of
// two padding cells gives the padding back, so after a fold the stored run is the shorter of the
// one before and the new half. `REAL` is false for a layer stored whole, and then every cell is
// read and written as before.
//
// The constants are the limbs the padded layer is written with (`extension::zero()`, `extension::one()`,
// `gkr_input_from_columns`) and a fold of two of them writes the same limbs back, so a round over
// the stored cells reads raw-identical values to one over the whole layer.
template <bool REAL>
__device__ __forceinline__ bool gkr_stored(int k, uint64_t i, uint64_t stored) {
    return !REAL || !(k & 1) || i < stored;
}

template <bool REAL>
__device__ __forceinline__ Fe gkr_cell(const uint64_t *f, int k, uint64_t i, uint64_t stored) {
    if (gkr_stored<REAL>(k, i, stored)) return load_ext(f + i * EXT_DEGREE);
    return k < 2 ? extension::zero() : extension::one();
}

// One round over `quarter` cube indices. The four halves are `p`, `p + half`, `q`, `q + half`
// (`half` ext3 cells each). With `fold`, they still hold the previous round's cube, twice as long,
// and each is bound to `s` on the way in — `f(x) + s·(f(x + 2Q) − f(x))` at `x` and `x + Q` — and
// written back where the next round reads it: thread `x` owns cells `x, x+Q, x+2Q, x+3Q` and no
// one else touches them. Then `h` at `t = 1` (`hi`), `t = 2` (`2·hi − lo`) and, with `want_h0`,
// `t = 0` (`lo`), each weighted by `e_hi[x >> low]·e_lo[x mod 2^low]`. Block partials go to
// `d_partials[(row·gridDim.x + block)·3]`, rows `H(1), H(2), H(0)`.
//
// `gkr_round_gruen_real` is the same round over a layer kept without its padding (see `gkr_cell`):
// `stored` is the run of the upper halves' cells held before this round's fold. A cell past it is
// read as the padding and a folded cell past it is not written — it is the padding again.
template <bool REAL, bool SLOT>
__device__ __forceinline__ void gkr_round_gruen_body(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t half, uint64_t quarter,
    uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(l),
    const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,
    uint32_t want_h0, uint64_t stored, uint64_t *__restrict__ d_partials, unsigned int *d_ticket,
    uint64_t *d_slot, uint64_t seq);

extern "C" __global__ __launch_bounds__(256, 2) void gkr_round_gruen(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t half, uint64_t quarter,
    uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(l),
    const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,
    uint32_t want_h0, uint64_t *__restrict__ d_partials) {
    gkr_round_gruen_body<false, false>(p, q, half, quarter, fold, EXT_ARGS(s), EXT_ARGS(l), e_hi,
                                       e_lo, low, want_h0, 0, d_partials, nullptr, nullptr, 0);
}

extern "C" __global__ __launch_bounds__(256, 2) void gkr_round_gruen_real(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t half, uint64_t quarter,
    uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(l),
    const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,
    uint32_t want_h0, uint64_t stored, uint64_t *__restrict__ d_partials) {
    gkr_round_gruen_body<true, false>(p, q, half, quarter, fold, EXT_ARGS(s), EXT_ARGS(l), e_hi,
                                      e_lo, low, want_h0, stored, d_partials, nullptr, nullptr, 0);
}

// The two rounds again with their sums through a slot (`slot_sums`): no second launch.
extern "C" __global__ __launch_bounds__(256, 2) void gkr_round_gruen_slot(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t half, uint64_t quarter,
    uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(l),
    const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,
    uint32_t want_h0, uint64_t *__restrict__ d_partials, unsigned int *d_ticket, uint64_t *d_slot,
    uint64_t seq) {
    gkr_round_gruen_body<false, true>(p, q, half, quarter, fold, EXT_ARGS(s), EXT_ARGS(l), e_hi,
                                      e_lo, low, want_h0, 0, d_partials, d_ticket, d_slot, seq);
}

extern "C" __global__ __launch_bounds__(256, 2) void gkr_round_gruen_real_slot(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t half, uint64_t quarter,
    uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(l),
    const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,
    uint32_t want_h0, uint64_t stored, uint64_t *__restrict__ d_partials, unsigned int *d_ticket,
    uint64_t *d_slot, uint64_t seq) {
    gkr_round_gruen_body<true, true>(p, q, half, quarter, fold, EXT_ARGS(s), EXT_ARGS(l), e_hi, e_lo,
                                     low, want_h0, stored, d_partials, d_ticket, d_slot, seq);
}

template <bool REAL, bool SLOT>
__device__ __forceinline__ void gkr_round_gruen_body(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t half, uint64_t quarter,
    uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(l),
    const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,
    uint32_t want_h0, uint64_t stored, uint64_t *__restrict__ d_partials, unsigned int *d_ticket,
    uint64_t *d_slot, uint64_t seq) {
    Fe s = extension::make(EXT_ARGS(s));
    Fe lambda = extension::make(EXT_ARGS(l));
    uint64_t *factors[4] = {p, p + half * EXT_DEGREE, q, q + half * EXT_DEGREE};
    uint64_t mask = ((uint64_t)1 << low) - 1;
    Fe acc1 = extension::zero(), acc2 = extension::zero(), acc0 = extension::zero();
    for (uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; x < quarter;
         x += (uint64_t)gridDim.x * blockDim.x) {
        Fe lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint64_t *f = factors[k];
            if (fold) {
                Fe a = gkr_cell<REAL>(f, k, x, stored);
                Fe b = gkr_cell<REAL>(f, k, x + quarter, stored);
                Fe c = gkr_cell<REAL>(f, k, x + 2 * quarter, stored);
                Fe d = gkr_cell<REAL>(f, k, x + 3 * quarter, stored);
                lo[k] = extension::add(a, extension::mul(s, extension::sub(c, a)));
                hi[k] = extension::add(b, extension::mul(s, extension::sub(d, b)));
                if (gkr_stored<REAL>(k, x, stored)) {
                    extension::store(f + x * EXT_DEGREE, lo[k]);
                }
                if (gkr_stored<REAL>(k, x + quarter, stored)) {
                    extension::store(f + (x + quarter) * EXT_DEGREE, hi[k]);
                }
            } else {
                lo[k] = gkr_cell<REAL>(f, k, x, stored);
                hi[k] = gkr_cell<REAL>(f, k, x + quarter, stored);
            }
        }
        Fe w = extension::mul(load_ext(e_hi + (x >> low) * EXT_DEGREE), load_ext(e_lo + (x & mask) * EXT_DEGREE));
        acc1 = extension::add(acc1, extension::mul(w, gkr_h(hi[0], hi[1], hi[2], hi[3], lambda)));
        Fe two[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            two[k] = extension::sub(extension::add(hi[k], hi[k]), lo[k]);
        }
        acc2 = extension::add(acc2, extension::mul(w, gkr_h(two[0], two[1], two[2], two[3], lambda)));
        if (want_h0) {
            acc0 = extension::add(acc0, extension::mul(w, gkr_h(lo[0], lo[1], lo[2], lo[3], lambda)));
        }
    }

    extern __shared__ uint64_t shared[];
    uint32_t rows = want_h0 ? 3 : 2;
    for (uint32_t row = 0; row < rows; row++) {
        Fe mine = row == 0 ? acc1 : row == 1 ? acc2 : acc0;
        extension::store(shared + threadIdx.x * EXT_DEGREE, mine);
        __syncthreads();
        for (uint32_t width = blockDim.x / 2; width > 0; width >>= 1) {
            if (threadIdx.x < width) {
                Fe sum = extension::add(load_ext(shared + threadIdx.x * EXT_DEGREE),
                                    load_ext(shared + (threadIdx.x + width) * EXT_DEGREE));
                extension::store(shared + threadIdx.x * EXT_DEGREE, sum);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            uint64_t at = ((uint64_t)row * gridDim.x + blockIdx.x) * EXT_DEGREE;
            extension::store(d_partials + at, extension::load(shared));
        }
        __syncthreads();
    }
    if (SLOT) slot_sums(d_partials, rows, d_ticket, d_slot, seq);
}

// The rounds' end: each half bound to the last challenge `s` (with `fold`) from its `2·cells` cube
// down to `cells`, written in place and to `out[(k·cells + y)·3]`, halves in the order `p_lo, p_hi,
// q_lo, q_hi` — what the host tail starts from. Thread `y` reads cells `y` and `y + cells` and
// writes cell `y` only.
//
// `gkr_gruen_finish_real` is the same over a layer kept without its padding: `stored` is the run of
// the upper halves' cells held (see `gkr_cell`). Every cell of `out` is written.
template <bool REAL>
__device__ __forceinline__ void gkr_gruen_finish_body(uint64_t *__restrict__ p,
                                                      uint64_t *__restrict__ q, uint64_t half,
                                                      uint64_t cells, uint32_t fold, EXT_PARAMS(s), uint64_t stored,
                                                      uint64_t *__restrict__ out);

extern "C" __global__ void gkr_gruen_finish(uint64_t *__restrict__ p, uint64_t *__restrict__ q,
                                            uint64_t half, uint64_t cells, uint32_t fold,
                                            EXT_PARAMS(s),
                                            uint64_t *__restrict__ out) {
    gkr_gruen_finish_body<false>(p, q, half, cells, fold, EXT_ARGS(s), 0, out);
}

extern "C" __global__ void gkr_gruen_finish_real(uint64_t *__restrict__ p,
                                                 uint64_t *__restrict__ q, uint64_t half,
                                                 uint64_t cells, uint32_t fold, EXT_PARAMS(s), uint64_t stored,
                                                 uint64_t *__restrict__ out) {
    gkr_gruen_finish_body<true>(p, q, half, cells, fold, EXT_ARGS(s), stored, out);
}

template <bool REAL>
__device__ __forceinline__ void gkr_gruen_finish_body(uint64_t *__restrict__ p,
                                                      uint64_t *__restrict__ q, uint64_t half,
                                                      uint64_t cells, uint32_t fold, EXT_PARAMS(s), uint64_t stored,
                                                      uint64_t *__restrict__ out) {
    Fe s = extension::make(EXT_ARGS(s));
    uint64_t total = 4 * cells;
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < total;
         task += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t k = task / cells;
        uint64_t y = task - k * cells;
        uint64_t *f = (k < 2 ? p : q) + (k & 1) * half * EXT_DEGREE;
        Fe v = gkr_cell<REAL>(f, (int)k, y, stored);
        if (fold) {
            Fe hi = gkr_cell<REAL>(f, (int)k, y + cells, stored);
            v = extension::add(v, extension::mul(s, extension::sub(hi, v)));
            if (gkr_stored<REAL>((int)k, y, stored)) {
                extension::store(f + y * EXT_DEGREE, v);
            }
        }
        uint64_t *at = out + task * EXT_DEGREE;
        extension::store(at, v);
    }
}

// ── Two tree layers a round's step (`multilinear::gkr_lockstep`, the two-layer ladder) ─────────
//
// A step proves layer `ℓ` against layer `ℓ + 2`, whose four quarters `j = 0..3` hold index
// `b = 2b₁ + b₂` at cell `j·stride` of `p` and of `q`. The middle layer's halves `r = b₂` are the
// folds of quarters `r` (`b₁ = 0`) and `r + 2` (`b₁ = 1`):
//
//   N_r = p_r·q_{r+2} + p_{r+2}·q_r,   D_r = q_r·q_{r+2},
//   N + λQ = N₀D₁ + N₁D₀ + λD₀D₁ = Σ_r (N_r + (λ/2)·D_r)·D_{1−r}.
//
// A thread PAIR a cube index: lanes `2i, 2i + 1` take index `x`, and lane `r = lane & 1` owns
// quarters `r` and `r + 2` of `p` and `q` — four factors, loaded, folded by the previous challenge
// and written back as one thread of `gkr_round_gruen` does. Each lane makes, with `w` the weight
// `e_hi[x >> low]·e_lo[x mod 2^low]` and `h = λ/2`,
//
//   Y'_r = (w·q_r)·q_{r+2} = w·D_r,   Z_r = q_{r+2}·(p_r + h·q_r) + p_{r+2}·q_r = N_r + h·D_r,
//
// trades `Y'` with its partner (nine limbs) and sums `Z_r(t)·Y'_{1−r}(t)` at `t = 1..4`: the pair
// adds `w·(N + λQ)`. Every factor is linear in the round's `t`, so each product of two of them is a
// quadratic, held by its values at `t = 0, 1` and its `t²` coefficient (three multiplications), and
// `t = 1..4` are walked by finite differences. Ext3 multiplications a lane: 8 folds, 1 weight,
// 2 for `w·q_r`, 3 for `Y'`, 2 for `h·q_r`, 6 for `Z`, 4 points — 26 on a folding round, 18 on the
// first (the bench's pair kernel spent 28 and 20).
//
// Each lane's four row sums live in shared memory (limb-major, `volatile`), not in registers
// across the loop: `12·blockDim` u64, then the reduction's `4·warps·3`. The block's rows reduce by
// warp shuffles, lane 0 of each warp to shared memory, thread 0 over the warps, into
// `d_partials[(row·gridDim.x + block)·3]`, rows `H(1)..H(4)`. `H(0)` is its own pass
// (`gkr2_round_h0`), run after the round on the same grid and block: it is wanted only where
// `1 − u_j = 0`.
//
// The lane loop runs whole warps, so every lane reaches every shuffle; a lane past the cube runs
// with zero values and a zero weight and adds nothing. `gkr2_round_real` is the same round over an
// input layer kept without its padding: quarter `j ≥ 2` holds only its first `stored_j` cells (the
// padding is the layer's tail, so quarters 0 and 1 are whole), and past them reads the padding's
// `0/1` and writes nothing, as `gkr_cell` does for today's halves. No address past a stored run is
// formed.

// The two-layer rounds' ext3 product: the same raw limbs as `extension::mul`, its three u128 sums as
// 32-bit carry chains and the reduction as `sub.cc`/`addc` (KAT'd bit-identical over 4.19 M
// inputs including overflow count 2; the round tests compare it limb for limb). Round 0 of a
// step is ALU-bound (0.86x with it); the folding rounds are memory-bound. Off the card (the host
// KAT's shim) it is `extension::mul` itself.
namespace gkr2_ext3 {
#ifdef __CUDA_ARCH__

__device__ __forceinline__ uint64_t reduce128(uint64_t lo, uint64_t hi) {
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
        : "r"((uint32_t)lo), "r"((uint32_t)(lo >> 32)), "r"((uint32_t)hi),
          "r"((uint32_t)(hi >> 32)));
    return ((uint64_t)r1 << 32) | r0;
}

__device__ __forceinline__ uint64_t dot3(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1,
                                         uint64_t a2, uint64_t b2) {
    uint64_t lo0 = a0 * b0, hi0 = __umul64hi(a0, b0);
    uint64_t lo1 = a1 * b1, hi1 = __umul64hi(a1, b1);
    uint64_t lo2 = a2 * b2, hi2 = __umul64hi(a2, b2);
    uint32_t r0, r1, r2, r3, r4;
    asm("{\n\t"
        "add.cc.u32 %0, %5, %9;\n\taddc.cc.u32 %1, %6, %10;\n\t"
        "addc.cc.u32 %2, %7, %11;\n\taddc.cc.u32 %3, %8, %12;\n\taddc.u32 %4, 0, 0;\n\t"
        "add.cc.u32 %0, %0, %13;\n\taddc.cc.u32 %1, %1, %14;\n\t"
        "addc.cc.u32 %2, %2, %15;\n\taddc.cc.u32 %3, %3, %16;\n\taddc.u32 %4, %4, 0;\n\t}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4)
        : "r"((uint32_t)lo0), "r"((uint32_t)(lo0 >> 32)), "r"((uint32_t)hi0),
          "r"((uint32_t)(hi0 >> 32)), "r"((uint32_t)lo1), "r"((uint32_t)(lo1 >> 32)),
          "r"((uint32_t)hi1), "r"((uint32_t)(hi1 >> 32)), "r"((uint32_t)lo2),
          "r"((uint32_t)(lo2 >> 32)), "r"((uint32_t)hi2), "r"((uint32_t)(hi2 >> 32)));
    uint64_t red = reduce128(((uint64_t)r1 << 32) | r0, ((uint64_t)r3 << 32) | r2);
    uint32_t q0 = (uint32_t)red, q1 = (uint32_t)(red >> 32);
    // EPSILON^2 = 0xfffffffe00000001, added once if r4 >= 1 and again if r4 >= 2, each through
    // `add_no_canonicalize` (an EPSILON bump on carry).
    asm("{\n\t.reg .u32 a0, a1, m, k;\n\t.reg .pred p;\n\t"
        "setp.ne.u32 p, %2, 0;\n\tselp.u32 a0, 1, 0, p;\n\tselp.u32 a1, 0xfffffffe, 0, p;\n\t"
        "add.cc.u32 %0, %0, a0;\n\taddc.cc.u32 %1, %1, a1;\n\taddc.u32 k, 0, 0;\n\tneg.s32 m, k;\n\t"
        "add.cc.u32 %0, %0, m;\n\taddc.u32 %1, %1, 0;\n\t"
        "setp.gt.u32 p, %2, 1;\n\tselp.u32 a0, 1, 0, p;\n\tselp.u32 a1, 0xfffffffe, 0, p;\n\t"
        "add.cc.u32 %0, %0, a0;\n\taddc.cc.u32 %1, %1, a1;\n\taddc.u32 k, 0, 0;\n\tneg.s32 m, k;\n\t"
        "add.cc.u32 %0, %0, m;\n\taddc.u32 %1, %1, 0;\n\t}"
        : "+r"(q0), "+r"(q1)
        : "r"(r4));
    return ((uint64_t)q1 << 32) | q0;
}

#endif  // __CUDA_ARCH__

__device__ __forceinline__ Fe mul(const Fe &x, const Fe &y) {
#ifndef __CUDA_ARCH__
    return extension::mul(x, y);
#else
#ifdef LAMBDA_VM_EXT4
    return extension::mul(x, y);
#else
    uint64_t b1_2 = goldilocks::add(y.b, y.b);
    uint64_t b2_2 = goldilocks::add(y.c, y.c);
    uint64_t c0 = dot3(x.a, y.a, x.b, b2_2, x.c, b1_2);
    uint64_t c1 = dot3(x.a, y.b, x.b, y.a, x.c, b2_2);
    uint64_t c2 = dot3(x.a, y.c, x.b, y.b, x.c, y.a);
    return extension::make(c0, c1, c2);
#endif
#endif
}

}  // namespace gkr2_ext3

__device__ __forceinline__ Fe gkr2_mul(const Fe &x, const Fe &y) { return gkr2_ext3::mul(x, y); }

// `gkr2_ext3::mul` beside `extension::mul` over `n` pairs, for the raw-limb test
// (`gkr::gkr2_ext3_mul_check`).
extern "C" __global__ void gkr2_ext3_mul_check(const uint64_t *__restrict__ a,
                                               const uint64_t *__restrict__ b, uint64_t n,
                                               uint64_t *__restrict__ got,
                                               uint64_t *__restrict__ want) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        const Fe x = load_ext(a + i * EXT_DEGREE), y = load_ext(b + i * EXT_DEGREE);
        const Fe g = gkr2_ext3::mul(x, y), w = extension::mul(x, y);
        extension::store(got + i * EXT_DEGREE, g);
        extension::store(want + i * EXT_DEGREE, w);
    }
}

template <bool REAL>
__device__ __forceinline__ bool gkr2_stored(bool upper, uint64_t i, uint64_t stored) {
    return !REAL || !upper || i < stored;
}

// Cell `i` of the quarter at cell offset `at` of `f`: stored, or the padding (`den`: `q`'s `1`).
template <bool REAL>
__device__ __forceinline__ Fe gkr2_cell(const uint64_t *f, uint64_t at, bool upper, bool den,
                                         uint64_t i, uint64_t stored) {
    if (gkr2_stored<REAL>(upper, i, stored)) return load_ext(f + (at + i) * EXT_DEGREE);
    return den ? extension::one() : extension::zero();
}

__device__ __forceinline__ void gkr2_store(uint64_t *f, uint64_t cell, const Fe &v) {
    extension::store(f + cell * EXT_DEGREE, v);
}

// One factor's values at `t = 0` (`lo`) and `t = 1` (`hi`) at cube index `x`: with `fold`, the
// quarter still holds the previous round's cube of `4·quarter` cells, bound to `s` on the way in
// (`f(x) + s·(f(x + 2Q) − f(x))` at `x` and `x + Q`) and written back where the next round reads it.
template <bool REAL>
__device__ __forceinline__ void gkr2_factor(uint64_t *f, uint64_t at, bool upper, bool den,
                                            uint64_t x, uint64_t quarter, uint32_t fold,
                                            const Fe &s, uint64_t stored, Fe &lo, Fe &hi) {
    if (fold) {
        Fe a = gkr2_cell<REAL>(f, at, upper, den, x, stored);
        Fe b = gkr2_cell<REAL>(f, at, upper, den, x + quarter, stored);
        Fe c = gkr2_cell<REAL>(f, at, upper, den, x + 2 * quarter, stored);
        Fe d = gkr2_cell<REAL>(f, at, upper, den, x + 3 * quarter, stored);
        lo = extension::add(a, gkr2_mul(s, extension::sub(c, a)));
        hi = extension::add(b, gkr2_mul(s, extension::sub(d, b)));
        if (gkr2_stored<REAL>(upper, x, stored)) gkr2_store(f, at + x, lo);
        if (gkr2_stored<REAL>(upper, x + quarter, stored)) gkr2_store(f, at + x + quarter, hi);
    } else {
        lo = gkr2_cell<REAL>(f, at, upper, den, x, stored);
        hi = gkr2_cell<REAL>(f, at, upper, den, x + quarter, stored);
    }
}

// A quadratic in `t`: its values at 0 and 1 and its `t²` coefficient.
struct Gkr2Quad {
    Fe v0, v1, c2;
};

// The product of two linear factors given at `t = 0` and `t = 1`.
__device__ __forceinline__ Gkr2Quad gkr2_prod(const Fe &lo_a, const Fe &hi_a, const Fe &lo_b,
                                              const Fe &hi_b) {
    Gkr2Quad r;
    r.v0 = gkr2_mul(lo_a, lo_b);
    r.v1 = gkr2_mul(hi_a, hi_b);
    r.c2 = gkr2_mul(extension::sub(hi_a, lo_a), extension::sub(hi_b, lo_b));
    return r;
}

__device__ __forceinline__ Gkr2Quad gkr2_qadd(const Gkr2Quad &a, const Gkr2Quad &b) {
    Gkr2Quad r;
    r.v0 = extension::add(a.v0, b.v0);
    r.v1 = extension::add(a.v1, b.v1);
    r.c2 = extension::add(a.c2, b.c2);
    return r;
}

__device__ __forceinline__ Fe gkr2_shfl(const Fe &v, int src) {
    Fe result;
#pragma unroll
    for (int limb = 0; limb < EXT_DEGREE; ++limb) {
        result[limb] = __shfl_sync(0xffffffffu, v[limb], src);
    }
    return result;
}

// A block's `rows` sums (`acc`, one per lane) by warp shuffles: lane 0 of each warp puts its
// warp's sums at `scratch` (`rows × warps` ext3) and thread 0 adds the warps' into `d_partials`
// from row `first`. Every lane of the block must reach it.
template <int ROWS>
__device__ __forceinline__ void gkr2_block_rows(const Fe (&acc)[ROWS], int first,
                                                uint64_t *scratch,
                                                uint64_t *__restrict__ d_partials) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
#pragma unroll
    for (int row = 0; row < ROWS; row++) {
        Fe v = acc[row];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = extension::add(v, gkr2_shfl(v, (int)(lane ^ off)));
        if (lane == 0) gkr2_store(scratch, (uint64_t)row * warps + warp, v);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int row = 0; row < ROWS; row++) {
            Fe sum = extension::zero();
            for (unsigned w = 0; w < warps; w++)
                sum = extension::add(sum, load_ext(scratch + ((uint64_t)row * warps + w) * EXT_DEGREE));
            gkr2_store(d_partials, (uint64_t)(first + row) * gridDim.x + blockIdx.x, sum);
        }
    }
}

template <bool REAL, bool SLOT>
__device__ __forceinline__ void gkr2_round_body(
    uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t stride, uint64_t quarter,
    uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(h),
    const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,
    uint64_t stored2, uint64_t stored3, uint64_t *__restrict__ d_partials,
    unsigned int *d_ticket, uint64_t *d_slot, uint64_t seq) {
    extern __shared__ uint64_t shared[];
    volatile uint64_t *sacc = shared;
    const unsigned nb = blockDim.x, tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const uint32_t r = lane & 1u;
    const int partner = (int)(lane ^ 1u);
    const Fe s = extension::make(EXT_ARGS(s));
    const Fe h = extension::make(EXT_ARGS(h));
    const uint64_t mask = ((uint64_t)1 << low) - 1;
    const uint64_t lanes = 2 * quarter;
    const uint64_t lo_at = (uint64_t)r * stride, hi_at = (uint64_t)(r + 2) * stride;
    const uint64_t stored = r == 0 ? stored2 : stored3;
#pragma unroll
    for (int k = 0; k < 4 * EXT_DEGREE; k++) sacc[k * nb + tid] = 0;
    for (uint64_t base = (uint64_t)blockIdx.x * nb + (tid & ~31u); base < lanes;
         base += (uint64_t)gridDim.x * nb) {
        const uint64_t g = base + lane;
        const uint64_t x = g >> 1;
        Fe pl_lo = extension::zero(), pl_hi = extension::zero(), ph_lo = extension::zero(), ph_hi = extension::zero();
        Fe ql_lo = extension::zero(), ql_hi = extension::zero(), qh_lo = extension::zero(), qh_hi = extension::zero();
        Fe w = extension::zero();
        if (g < lanes) {
            gkr2_factor<REAL>(p, lo_at, false, false, x, quarter, fold, s, 0, pl_lo, pl_hi);
            gkr2_factor<REAL>(p, hi_at, true, false, x, quarter, fold, s, stored, ph_lo, ph_hi);
            gkr2_factor<REAL>(q, lo_at, false, true, x, quarter, fold, s, 0, ql_lo, ql_hi);
            gkr2_factor<REAL>(q, hi_at, true, true, x, quarter, fold, s, stored, qh_lo, qh_hi);
            w = gkr2_mul(load_ext(e_hi + (x >> low) * EXT_DEGREE), load_ext(e_lo + (x & mask) * EXT_DEGREE));
        }
        // Y'_r = (w·q_r)·q_{r+2}, the partner's.
        const Gkr2Quad y =
            gkr2_prod(gkr2_mul(w, ql_lo), gkr2_mul(w, ql_hi), qh_lo, qh_hi);
        // Z_r = q_{r+2}·(p_r + h·q_r) + p_{r+2}·q_r.
        const Fe b_lo = extension::add(pl_lo, gkr2_mul(h, ql_lo));
        const Fe b_hi = extension::add(pl_hi, gkr2_mul(h, ql_hi));
        const Gkr2Quad z = gkr2_qadd(gkr2_prod(qh_lo, qh_hi, b_lo, b_hi),
                                     gkr2_prod(ph_lo, ph_hi, ql_lo, ql_hi));
        Gkr2Quad u;
        u.v0 = gkr2_shfl(y.v0, partner);
        u.v1 = gkr2_shfl(y.v1, partner);
        u.c2 = gkr2_shfl(y.c2, partner);
        // Walk both from t = 1: the value, its step to the next t, and the second difference.
        Fe zv = z.v1, zdd = extension::add(z.c2, z.c2);
        Fe zd = extension::add(extension::sub(z.v1, z.v0), zdd);
        Fe uv = u.v1, udd = extension::add(u.c2, u.c2);
        Fe ud = extension::add(extension::sub(u.v1, u.v0), udd);
#pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t > 0) {
                zv = extension::add(zv, zd);
                zd = extension::add(zd, zdd);
                uv = extension::add(uv, ud);
                ud = extension::add(ud, udd);
            }
            const Fe m = gkr2_mul(zv, uv);
            volatile uint64_t *at = sacc + (uint64_t)(t * EXT_DEGREE) * nb + tid;
            extension::store(at, extension::add(extension::load(at, nb), m), nb);
        }
    }
    Fe acc[4];
#pragma unroll
    for (int t = 0; t < 4; t++)
        acc[t] = extension::load(sacc + t * EXT_DEGREE * nb + tid, nb);
    gkr2_block_rows<4>(acc, 0, shared + 4 * EXT_DEGREE * (uint64_t)nb, d_partials);
    if (SLOT) slot_sums(d_partials, 4, d_ticket, d_slot, seq);
}

#define GKR2_ROUND(NAME, REAL)                                                                    \
    extern "C" __global__ __launch_bounds__(256, 2) void NAME(                                    \
        uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t stride, uint64_t quarter,    \
        uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(h), const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo,        \
        uint32_t low, uint64_t stored2, uint64_t stored3, uint64_t *__restrict__ d_partials) {    \
        gkr2_round_body<REAL, false>(p, q, stride, quarter, fold, EXT_ARGS(s), EXT_ARGS(h), e_hi,  \
                                     e_lo, low, stored2, stored3, d_partials, nullptr, nullptr,  \
                                     0);                                                          \
    }
GKR2_ROUND(gkr2_round, false)
GKR2_ROUND(gkr2_round_real, true)

// The two rounds again with their sums through a slot (`slot_sums`): no second launch.
#define GKR2_ROUND_SLOT(NAME, REAL)                                                               \
    extern "C" __global__ __launch_bounds__(256, 2) void NAME(                                    \
        uint64_t *__restrict__ p, uint64_t *__restrict__ q, uint64_t stride, uint64_t quarter,    \
        uint32_t fold, EXT_PARAMS(s), EXT_PARAMS(h), const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo,        \
        uint32_t low, uint64_t stored2, uint64_t stored3, uint64_t *__restrict__ d_partials,      \
        unsigned int *d_ticket, uint64_t *d_slot, uint64_t seq) {                                 \
        gkr2_round_body<REAL, true>(p, q, stride, quarter, fold, EXT_ARGS(s), EXT_ARGS(h), e_hi,   \
                                    e_lo, low, stored2, stored3, d_partials, d_ticket, d_slot,   \
                                    seq);                                                         \
    }
GKR2_ROUND_SLOT(gkr2_round_slot, false)
GKR2_ROUND_SLOT(gkr2_round_real_slot, true)


// `H(0)` of a round, after it: one thread a cube index reads the eight factors' cells at `t = 0`
// (the halves the round folded and wrote back, or the layer's own in a round without a fold) and
// sums `w·(N + λQ)` there into row 4 of the round's partials. Launched on the round's grid and
// block, so its partials sit where the round's would. `stored2`, `stored3` are the runs after the
// round's fold.
template <bool REAL>
__device__ __forceinline__ void gkr2_round_h0_body(
    const uint64_t *__restrict__ p, const uint64_t *__restrict__ q, uint64_t stride,
    uint64_t quarter, EXT_PARAMS(l), const uint64_t *__restrict__ e_hi,
    const uint64_t *__restrict__ e_lo, uint32_t low, uint64_t stored2, uint64_t stored3,
    uint64_t *__restrict__ d_partials) {
    extern __shared__ uint64_t shared[];
    const Fe lambda = extension::make(EXT_ARGS(l));
    const uint64_t mask = ((uint64_t)1 << low) - 1;
    Fe acc[1] = {extension::zero()};
    for (uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; x < quarter;
         x += (uint64_t)gridDim.x * blockDim.x) {
        Fe n[2], d[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const uint64_t lo_at = (uint64_t)r * stride, hi_at = (uint64_t)(r + 2) * stride;
            const uint64_t stored = r == 0 ? stored2 : stored3;
            const Fe p_lo = gkr2_cell<REAL>(p, lo_at, false, false, x, 0);
            const Fe p_hi = gkr2_cell<REAL>(p, hi_at, true, false, x, stored);
            const Fe q_lo = gkr2_cell<REAL>(q, lo_at, false, true, x, 0);
            const Fe q_hi = gkr2_cell<REAL>(q, hi_at, true, true, x, stored);
            n[r] = extension::add(extension::mul(p_lo, q_hi), extension::mul(p_hi, q_lo));
            d[r] = extension::mul(q_lo, q_hi);
        }
        const Fe dd = extension::mul(d[0], d[1]);
        const Fe v = extension::add(extension::add(extension::mul(n[0], d[1]), extension::mul(n[1], d[0])),
                                extension::mul(lambda, dd));
        const Fe w = extension::mul(load_ext(e_hi + (x >> low) * EXT_DEGREE), load_ext(e_lo + (x & mask) * EXT_DEGREE));
        acc[0] = extension::add(acc[0], extension::mul(w, v));
    }
    gkr2_block_rows<1>(acc, 4, shared, d_partials);
}

#define GKR2_ROUND_H0(NAME, REAL)                                                                 \
    extern "C" __global__ __launch_bounds__(256) void NAME(                                       \
        const uint64_t *__restrict__ p, const uint64_t *__restrict__ q, uint64_t stride,          \
        uint64_t quarter, EXT_PARAMS(l),                                  \
        const uint64_t *__restrict__ e_hi, const uint64_t *__restrict__ e_lo, uint32_t low,       \
        uint64_t stored2, uint64_t stored3, uint64_t *__restrict__ d_partials) {                  \
        gkr2_round_h0_body<REAL>(p, q, stride, quarter, EXT_ARGS(l), e_hi, e_lo, low, stored2,    \
                                 stored3, d_partials);                                            \
    }
GKR2_ROUND_H0(gkr2_round_h0, false)
GKR2_ROUND_H0(gkr2_round_h0_real, true)

// The rounds' end: each of the eight factors bound to the last challenge `s` (with `fold`) from
// its `2·cells` cube down to `cells`, written to `out[(k·cells + y)·3]` in the order the proof lays
// a step's two halves out — `k = 4b₂ + f`, `f` = `p` of quarter `b₂`, `p` of quarter `b₂ + 2`, `q`
// of quarter `b₂`, `q` of quarter `b₂ + 2` (`h_{b₂}`'s `p_lo, p_hi, q_lo, q_hi`). Nothing is
// written back. `gkr2_finish_real` is the same over a layer kept without its padding.
template <bool REAL>
__device__ __forceinline__ void gkr2_finish_body(const uint64_t *__restrict__ p,
                                                 const uint64_t *__restrict__ q, uint64_t stride,
                                                 uint64_t cells, uint32_t fold, EXT_PARAMS(s), uint64_t stored2,
                                                 uint64_t stored3, uint64_t *__restrict__ out) {
    const Fe s = extension::make(EXT_ARGS(s));
    const uint64_t total = 8 * cells;
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < total;
         task += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t k = task / cells;
        const uint64_t y = task - k * cells;
        const uint64_t half = k >> 2, f = k & 3;
        const bool upper = (f & 1) != 0, den = f >= 2;
        const uint64_t quarter = half + (upper ? 2 : 0);
        const uint64_t stored = quarter == 2 ? stored2 : stored3;
        const uint64_t *base = den ? q : p;
        const uint64_t at = quarter * stride;
        Fe v = gkr2_cell<REAL>(base, at, upper, den, y, stored);
        if (fold) {
            const Fe hi = gkr2_cell<REAL>(base, at, upper, den, y + cells, stored);
            v = extension::add(v, extension::mul(s, extension::sub(hi, v)));
        }
        gkr2_store(out, task, v);
    }
}

extern "C" __global__ void gkr2_finish(const uint64_t *__restrict__ p,
                                       const uint64_t *__restrict__ q, uint64_t stride,
                                       uint64_t cells, uint32_t fold, EXT_PARAMS(s), uint64_t *__restrict__ out) {
    gkr2_finish_body<false>(p, q, stride, cells, fold, EXT_ARGS(s), 0, 0, out);
}

extern "C" __global__ void gkr2_finish_real(const uint64_t *__restrict__ p,
                                            const uint64_t *__restrict__ q, uint64_t stride,
                                            uint64_t cells, uint32_t fold, EXT_PARAMS(s), uint64_t stored2,
                                            uint64_t stored3, uint64_t *__restrict__ out) {
    gkr2_finish_body<true>(p, q, stride, cells, fold, EXT_ARGS(s), stored2, stored3, out);
}

// The fraction tree's input layer straight from the table's base columns
// (`crate::gkr::input_from_columns`): cell `(s, r)` of `p` and `q` for every interaction slot
// `s < slots` and row `r`, both sides in one launch, where the old path lifts every column into
// the extension and runs one program launch per side. Side `2s` (numerator) and `2s + 1`
// (denominator) are `constant + Σ coeff·column[(r + shift) mod rows]` over their terms — base ×
// ext3 products, the same field values the lifted program computes. Slots from `interactions` on
// are the padding's `0/1`.
//
// `d_side_start` (2·interactions + 1 entries) indexes the terms; term `t` is two u64 in `d_terms`
// — where its column starts in `d_columns` and its shift, already reduced mod `rows` — and its
// coefficient at `d_coeffs[3t]`. A side's constant is at `d_constants[3·side]`.
extern "C" __global__ void gkr_input_from_columns(
    const uint64_t *__restrict__ d_columns, uint64_t rows,
    const uint32_t *__restrict__ d_side_start, const uint64_t *__restrict__ d_terms,
    const uint64_t *__restrict__ d_coeffs, const uint64_t *__restrict__ d_constants,
    uint64_t interactions, uint64_t slots, uint64_t *__restrict__ p, uint64_t *__restrict__ q) {
    uint64_t total = slots * rows;
    for (uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; task < total;
         task += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t s = task / rows;
        uint64_t r = task - s * rows;
        Fe side[2];
        if (s < interactions) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                uint64_t which = 2 * s + h;
                Fe acc = load_ext(d_constants + which * EXT_DEGREE);
                for (uint32_t t = d_side_start[which]; t < d_side_start[which + 1]; t++) {
                    uint64_t k = r + d_terms[2 * t + 1];
                    if (k >= rows) k -= rows;
                    uint64_t value = d_columns[d_terms[2 * t] + k];
                    acc = extension::add(acc, extension::mul_base(load_ext(d_coeffs + (uint64_t)t * EXT_DEGREE), value));
                }
                side[h] = acc;
            }
        } else {
            side[0] = extension::zero();
            side[1] = extension::one();
        }
        uint64_t *at = p + task * EXT_DEGREE;
        extension::store(at, side[0]);
        at = q + task * EXT_DEGREE;
        extension::store(at, side[1]);
    }
}

// One input cell `(s, r)` from the columns, as `gkr_input_from_columns` makes it: slot `s` is
// interaction `s`'s two sides, or the padding's `0/1` from `interactions` on.
__device__ __forceinline__ void gkr_input_cell(
    const uint64_t *__restrict__ d_columns, uint64_t rows,
    const uint32_t *__restrict__ d_side_start, const uint64_t *__restrict__ d_terms,
    const uint64_t *__restrict__ d_coeffs, const uint64_t *__restrict__ d_constants,
    uint64_t interactions, uint64_t s, uint64_t r, Fe &p_cell, Fe &q_cell) {
    if (s >= interactions) {
        p_cell = extension::zero();
        q_cell = extension::one();
        return;
    }
    Fe side[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        uint64_t which = 2 * s + h;
        Fe acc = load_ext(d_constants + which * EXT_DEGREE);
        for (uint32_t t = d_side_start[which]; t < d_side_start[which + 1]; t++) {
            uint64_t k = r + d_terms[2 * t + 1];
            if (k >= rows) k -= rows;
            uint64_t value = d_columns[d_terms[2 * t] + k];
            acc = extension::add(acc, extension::mul_base(load_ext(d_coeffs + (uint64_t)t * EXT_DEGREE), value));
        }
        side[h] = acc;
    }
    p_cell = side[0];
    q_cell = side[1];
}

// The input layer and the two tree levels above it in one pass: thread `i` of `quarter = cube/4`
// makes the four input cells `i`, `i + quarter`, `i + 2·quarter`, `i + 3·quarter` (the four that fold
// together; cell `s·rows + r` is slot `s` at row `r`), writes those of the first `stored_slots`
// slots into `p`/`q` (the padding's are written only when the layer is kept whole), writes the two
// cells of the level above (`i`, `i + quarter`) and folds them into cell `i` of the level above
// that. So the tree never reads the input layer back. The same cells and levels as
// `gkr_input_from_columns` followed by `fraction_fold2_ext3`.
extern "C" __global__ __launch_bounds__(256, 2) void gkr_input_fold2_from_columns(
    const uint64_t *__restrict__ d_columns, uint64_t rows,
    const uint32_t *__restrict__ d_side_start, const uint64_t *__restrict__ d_terms,
    const uint64_t *__restrict__ d_coeffs, const uint64_t *__restrict__ d_constants,
    uint64_t interactions, uint64_t stored_slots, uint64_t cube, uint64_t *__restrict__ p,
    uint64_t *__restrict__ q, uint64_t *__restrict__ p_mid, uint64_t *__restrict__ q_mid,
    uint64_t *__restrict__ p_out, uint64_t *__restrict__ q_out, uint32_t fault, uint32_t single) {
    uint64_t quarter = cube / 4;
    uint64_t stored = stored_slots * rows;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < quarter;
         i += (uint64_t)gridDim.x * blockDim.x) {
        Fe pc[4], qc[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint64_t cell = i + (uint64_t)k * quarter;
            uint64_t s = cell / rows;
            uint64_t r = cell - s * rows;
            gkr_input_cell(d_columns, rows, d_side_start, d_terms, d_coeffs, d_constants,
                           interactions, s, r, pc[k], qc[k]);
            if (cell < stored) {
                store_ext(p + cell * EXT_DEGREE, pc[k]);
                store_ext(q + cell * EXT_DEGREE, qc[k]);
            }
        }
        Fe pa, qa, pb, qb;
        fraction_pair(pc[0], pc[2], qc[0], qc[2], pa, qa);
        fraction_pair(pc[1], pc[3], qc[1], qc[3], pb, qb);
        if (single) {
            if (fault) {
                pa = extension::add(pa, extension::one());
                pb = extension::add(pb, extension::one());
            }
            store_ext(p_out + i * EXT_DEGREE, pa);
            store_ext(q_out + i * EXT_DEGREE, qa);
            store_ext(p_out + (i + quarter) * EXT_DEGREE, pb);
            store_ext(q_out + (i + quarter) * EXT_DEGREE, qb);
            continue;
        }
        if (p_mid) {
            store_ext(p_mid + i * EXT_DEGREE, pa);
            store_ext(q_mid + i * EXT_DEGREE, qa);
            store_ext(p_mid + (i + quarter) * EXT_DEGREE, pb);
            store_ext(q_mid + (i + quarter) * EXT_DEGREE, qb);
        }
        Fe pu, qu;
        fraction_pair(pa, pb, qa, qb, pu, qu);
        // ⛔ A negative control's fault only: the upper cell off by one.
        if (fault) pu = extension::add(pu, extension::one());
        store_ext(p_out + i * EXT_DEGREE, pu);
        store_ext(q_out + i * EXT_DEGREE, qu);
    }
}
