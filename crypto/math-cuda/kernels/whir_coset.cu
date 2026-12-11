// The values a first-round query's kept subtree holds, evaluated from the
// stacked multilinear instead of read out of its re-encoded codeword
// (`src/whir_coset.rs`, which states the identity and pins every kernel here
// against the host).
//
// The multilinear `f` has `2^n` hypercube values; its codeword is
// `P(ω^j)`, `P(x) = f̂(x^(2^(n-1)), …, x^2, x)` with hypercube bit `s` sent to
// `x^(2^(n-1-s))`. On the coset `ω^c·⟨ζ⟩`, `|⟨ζ⟩| = 2^L`, every bit `s < n-L`
// sees a constant `γ_s(c) = ω^(c·2^(n-1-s))` and folds away:
//
//   f'(rest) = f(rest, 0) + γ·(f(rest, 1) − f(rest, 0))
//
// Bit `s`'s constant depends on `c` modulo `2^(b+1+s)` only, so the low bits
// are folded once per residue class and shared by every coset in it: the
// tile kernel folds the low `A` bits of each `2^A`-value tile for every class
// any coset needs, the rest kernel folds the remaining bits per coset, and
// what is left (`2^L` values a coset) goes through its Möbius transform, a
// twist by `ω^(c·i)` and one radix-2 NTT over `ζ`.
//
// Values are non-canonical u64 throughout (`goldilocks.cuh`); the host
// compares canonical values.

#include "goldilocks.cuh"

using goldilocks::add;
using goldilocks::mul;
using goldilocks::sub;

// Tiles one block folds before it writes: a run of this many consecutive tile
// indices per class, so the writes are whole sectors.
#define COSET_TILES_PER_BLOCK 8
// Most tile levels (`A`): a tile of 256 values, the block's width.
#define COSET_MAX_TILE_LEVELS 8

__device__ __forceinline__ uint64_t coset_fold(uint64_t f0, uint64_t f1, uint64_t gamma) {
    return add(f0, mul(gamma, sub(f1, f0)));
}

__device__ __forceinline__ uint64_t coset_pow(uint64_t base, uint64_t exp) {
    uint64_t acc = 1;
    while (exp > 0) {
        if (exp & 1ull) acc = mul(acc, base);
        base = mul(base, base);
        exp >>= 1;
    }
    return acc;
}

// Folds the low `levels` bits of every `2^levels`-value tile of `f` for every
// class the plan lists.
//
// Level `t` lists `count[t]` classes at `offset[t]` in `parent`/`gamma`:
// class `k`'s parent is its residue one level down (row `parent[k]` of the
// level before; level 0's parent is the tile itself, row 0), and `gamma[k]` is
// its constant for bit `t`. Level `t` holds `count[t]` rows of
// `2^(levels-1-t)` values, so a level's buffer is `buf_len` at most.
//
// Output: `slab[k·num_tiles + T]`, `k` a class of the last level, `T` the tile.
//
// Shared memory (dynamic): gamma[total] · buf0[buf_len] · buf1[buf_len] ·
// fin[count[levels-1]·TILES] · parent[total] (u32).
extern "C" __global__ void __launch_bounds__(256)
coset_fold_tiles(const uint64_t *__restrict__ f, uint64_t num_tiles, uint32_t levels,
                 const uint32_t *__restrict__ count, const uint32_t *__restrict__ offset,
                 const uint32_t *__restrict__ parent, const uint64_t *__restrict__ gamma,
                 uint32_t total, uint32_t buf_len, uint64_t *__restrict__ slab) {
    extern __shared__ uint64_t coset_smem[];
    __shared__ uint32_t s_count[COSET_MAX_TILE_LEVELS];
    __shared__ uint32_t s_offset[COSET_MAX_TILE_LEVELS];

    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    if (tid < levels) {
        s_count[tid] = count[tid];
        s_offset[tid] = offset[tid];
    }
    __syncthreads();
    const uint32_t last_count = s_count[levels - 1];

    uint64_t *s_gamma = coset_smem;
    uint64_t *buf0 = s_gamma + total;
    uint64_t *buf1 = buf0 + buf_len;
    uint64_t *fin = buf1 + buf_len;
    uint32_t *s_parent = (uint32_t *)(fin + (uint64_t)last_count * COSET_TILES_PER_BLOCK);
    for (uint32_t x = tid; x < total; x += bdim) {
        s_gamma[x] = gamma[x];
        s_parent[x] = parent[x];
    }

    const uint32_t tile = 1u << levels;
    // A pass a group of tiles, the grid striding over the groups: one pass a
    // block at the full grid, more under a cap.
    for (uint64_t first = (uint64_t)blockIdx.x * COSET_TILES_PER_BLOCK; first < num_tiles;
         first += (uint64_t)gridDim.x * COSET_TILES_PER_BLOCK) {
        for (uint32_t i = 0; i < COSET_TILES_PER_BLOCK; ++i) {
            const uint64_t at = first + i;
            if (at >= num_tiles) break;  // the same for every thread of the block
            const uint64_t *src = f + at * tile;
            // The previous tile's last level read buf0's partner; the barrier at
            // that level's end ordered it before this write.
            for (uint32_t x = tid; x < tile; x += bdim) buf0[x] = src[x];
            __syncthreads();
            uint64_t *in = buf0;
            uint64_t *out = buf1;
            uint32_t width = tile;
            for (uint32_t t = 0; t < levels; ++t) {
                const uint32_t cnt = s_count[t];
                const uint32_t off = s_offset[t];
                const uint32_t log_half = levels - 1 - t;
                const uint32_t half = 1u << log_half;
                const uint32_t outputs = cnt << log_half;
                const bool last = t + 1 == levels;
                for (uint32_t o = tid; o < outputs; o += bdim) {
                    const uint32_t k = o >> log_half;
                    const uint32_t j = o & (half - 1);
                    const uint64_t *row = in + (uint64_t)s_parent[off + k] * width + 2 * j;
                    const uint64_t r = coset_fold(row[0], row[1], s_gamma[off + k]);
                    if (last) {
                        fin[(uint64_t)k * COSET_TILES_PER_BLOCK + i] = r;
                    } else {
                        out[o] = r;
                    }
                }
                __syncthreads();
                uint64_t *swap = in;
                in = out;
                out = swap;
                width = half;
            }
        }

        for (uint32_t x = tid; x < last_count * COSET_TILES_PER_BLOCK; x += bdim) {
            const uint32_t k = x / COSET_TILES_PER_BLOCK;
            const uint64_t at = first + x % COSET_TILES_PER_BLOCK;
            if (at < num_tiles) slab[(uint64_t)k * num_tiles + at] = fin[x];
        }
        // The next pass's tiles write `fin` again.
        __syncthreads();
    }
}

// The stack read where it lies: its parts (columns), sorted by their offset in
// the stack and disjoint, are `part_len[p]` values at `part_off[p]` in the stack
// and at `part_at[p]` in the store's buffer `data`; every other value is zero.
//
// A tile's map entry is the part that holds all of it, `COSET_TILE_ZERO` when
// no part touches it, or `COSET_TILE_MIXED` (shorter columns, a column's end,
// zeros) when its values are looked up one by one.
#define COSET_TILE_ZERO 0xffffffffu
#define COSET_TILE_MIXED 0xfffffffeu

// The number of parts whose offset is at most `e`: the last of them is the only
// one that can hold `e`.
__device__ __forceinline__ uint32_t coset_parts_upto(const uint64_t *__restrict__ part_off,
                                                     uint32_t nparts, uint64_t e) {
    uint32_t lo = 0, hi = nparts;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (part_off[mid] <= e) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// One thread a tile of `2^tile_bits` values, the grid striding over them.
extern "C" __global__ void coset_tile_map(const uint64_t *__restrict__ part_off,
                                          const uint64_t *__restrict__ part_len, uint32_t nparts,
                                          uint32_t tile_bits, uint64_t num_tiles,
                                          uint32_t *__restrict__ map) {
    for (uint64_t tile = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; tile < num_tiles;
         tile += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t start = tile << tile_bits;
        const uint64_t end = start + (1ull << tile_bits);
        const uint32_t upto = coset_parts_upto(part_off, nparts, start);
        uint32_t kind = COSET_TILE_ZERO;
        if (upto > 0) {
            const uint32_t p = upto - 1;
            const uint64_t past = part_off[p] + part_len[p];
            if (past >= end) kind = p;
            else if (past > start) kind = COSET_TILE_MIXED;
        }
        // The next part, past `start`, starting before the tile's end.
        if (kind == COSET_TILE_ZERO && upto < nparts && part_off[upto] < end)
            kind = COSET_TILE_MIXED;
        map[tile] = kind;
    }
}

// `coset_fold_tiles` over the stack read where it lies (the map above): a tile
// one part holds is read from the store; a zero tile folds to zero for every
// class (`f0 + γ·(f1 − f0)` at `f0 = f1 = 0` is the word 0), so its outputs are
// written as zeros and its levels skipped; a mixed tile is read value by value.
// The same words as `coset_fold_tiles` over the assembled stack.
extern "C" __global__ void __launch_bounds__(256)
coset_fold_tiles_parts(const uint64_t *__restrict__ data, const uint32_t *__restrict__ map,
                       const uint64_t *__restrict__ part_off, const uint64_t *__restrict__ part_len,
                       const uint64_t *__restrict__ part_at, uint32_t nparts, uint64_t num_tiles,
                       uint32_t levels, const uint32_t *__restrict__ count,
                       const uint32_t *__restrict__ offset, const uint32_t *__restrict__ parent,
                       const uint64_t *__restrict__ gamma, uint32_t total, uint32_t buf_len,
                       uint64_t *__restrict__ slab) {
    extern __shared__ uint64_t coset_smem[];
    __shared__ uint32_t s_count[COSET_MAX_TILE_LEVELS];
    __shared__ uint32_t s_offset[COSET_MAX_TILE_LEVELS];

    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    if (tid < levels) {
        s_count[tid] = count[tid];
        s_offset[tid] = offset[tid];
    }
    __syncthreads();
    const uint32_t last_count = s_count[levels - 1];

    uint64_t *s_gamma = coset_smem;
    uint64_t *buf0 = s_gamma + total;
    uint64_t *buf1 = buf0 + buf_len;
    uint64_t *fin = buf1 + buf_len;
    uint32_t *s_parent = (uint32_t *)(fin + (uint64_t)last_count * COSET_TILES_PER_BLOCK);
    for (uint32_t x = tid; x < total; x += bdim) {
        s_gamma[x] = gamma[x];
        s_parent[x] = parent[x];
    }

    const uint32_t tile = 1u << levels;
    // A pass a group of tiles, the grid striding over the groups, as in
    // `coset_fold_tiles`.
    for (uint64_t first = (uint64_t)blockIdx.x * COSET_TILES_PER_BLOCK; first < num_tiles;
         first += (uint64_t)gridDim.x * COSET_TILES_PER_BLOCK) {
        for (uint32_t i = 0; i < COSET_TILES_PER_BLOCK; ++i) {
            const uint64_t at = first + i;
            if (at >= num_tiles) break;  // the same for every thread of the block
            const uint32_t kind = map[at];  // the same for every thread of the block
            if (kind == COSET_TILE_ZERO) {
                for (uint32_t k = tid; k < last_count; k += bdim)
                    fin[(uint64_t)k * COSET_TILES_PER_BLOCK + i] = 0;
                continue;
            }
            const uint64_t base = at << levels;
            if (kind == COSET_TILE_MIXED) {
                for (uint32_t x = tid; x < tile; x += bdim) {
                    const uint64_t e = base + x;
                    const uint32_t upto = coset_parts_upto(part_off, nparts, e);
                    uint64_t v = 0;
                    if (upto > 0) {
                        const uint32_t p = upto - 1;
                        if (e < part_off[p] + part_len[p])
                            v = data[part_at[p] + (e - part_off[p])];
                    }
                    buf0[x] = v;
                }
            } else {
                const uint64_t *src = data + part_at[kind] + (base - part_off[kind]);
                for (uint32_t x = tid; x < tile; x += bdim) buf0[x] = src[x];
            }
            // The previous folded tile's last level read buf0's partner; the
            // barrier at that level's end ordered it before this write.
            __syncthreads();
            uint64_t *in = buf0;
            uint64_t *out = buf1;
            uint32_t width = tile;
            for (uint32_t t = 0; t < levels; ++t) {
                const uint32_t cnt = s_count[t];
                const uint32_t off = s_offset[t];
                const uint32_t log_half = levels - 1 - t;
                const uint32_t half = 1u << log_half;
                const uint32_t outputs = cnt << log_half;
                const bool last = t + 1 == levels;
                for (uint32_t o = tid; o < outputs; o += bdim) {
                    const uint32_t k = o >> log_half;
                    const uint32_t j = o & (half - 1);
                    const uint64_t *row = in + (uint64_t)s_parent[off + k] * width + 2 * j;
                    const uint64_t r = coset_fold(row[0], row[1], s_gamma[off + k]);
                    if (last) {
                        fin[(uint64_t)k * COSET_TILES_PER_BLOCK + i] = r;
                    } else {
                        out[o] = r;
                    }
                }
                __syncthreads();
                uint64_t *swap = in;
                in = out;
                out = swap;
                width = half;
            }
        }
        // A zero tile's outputs were written without a barrier after them.
        __syncthreads();

        for (uint32_t x = tid; x < last_count * COSET_TILES_PER_BLOCK; x += bdim) {
            const uint32_t k = x / COSET_TILES_PER_BLOCK;
            const uint64_t at = first + x % COSET_TILES_PER_BLOCK;
            if (at < num_tiles) slab[(uint64_t)k * num_tiles + at] = fin[x];
        }
        // The next pass's tiles write `fin` again.
        __syncthreads();
    }
}

// `coset_fold_tiles_parts` with one WARP a tile and no block barrier inside a tile, for an
// 8-level tile with at most 16 level-2 classes (`CosetPlan::takes_warp_tiles`; past that the rows'
// shared memory halves residency and the block kernel wins). Lane `l` holds the tile's values `8l..8l+7`; levels 0-2 fold them in registers,
// walking the class tree from each level-0 class down its (at most two) children a level, and
// leave each level-2 class's 32 values, one a lane, in the warp's rows. Levels 3-7 go a lane a
// level-3 class: the lane reads its parent's row (32 values), folds it to 16 and walks that
// class's subtree down to level 7 in registers, writing each level-7 value to `fin`. Every value
// is the same `coset_fold` of the same two words with the same constant as the block kernel's,
// so the slab is raw-identical. The block takes `COSET_TILES_PER_BLOCK` tiles a pass (warp `w`
// tiles `w`, `w + warps`, ...), one barrier before the slab write as today.
//
// `child[2·g]`, `child[2·g + 1]`: class `g`'s children's indices in the next level (`~0` for
// none), levels 0-6. Shared memory (dynamic): rows[warps][count[2]·33] · fin[count[7]·TILES],
// within the block kernel's 47 KiB ceiling for every plan this kernel takes (no opt-in).
// `fill_shared` (parity tests only; 0 in production): every pass first fills that shared memory
// with `shared_word`, so a slot read or copied before it is written shows in the slab.
#define COSET_WARP_ROW 33
extern "C" __global__ void __launch_bounds__(128)
coset_fold_tiles_parts_warp(const uint64_t *__restrict__ data, const uint32_t *__restrict__ map,
                            const uint64_t *__restrict__ part_off,
                            const uint64_t *__restrict__ part_len,
                            const uint64_t *__restrict__ part_at, uint32_t nparts,
                            uint64_t num_tiles, const uint32_t *__restrict__ count,
                            const uint32_t *__restrict__ offset,
                            const uint32_t *__restrict__ parent,
                            const uint32_t *__restrict__ child,
                            const uint64_t *__restrict__ gamma, uint64_t *__restrict__ slab,
                            uint32_t fill_shared, uint64_t shared_word) {
    extern __shared__ uint64_t coset_smem[];
    __shared__ uint32_t s_count[COSET_MAX_TILE_LEVELS];
    __shared__ uint32_t s_offset[COSET_MAX_TILE_LEVELS];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5, warps = blockDim.x >> 5;
    if (tid < COSET_MAX_TILE_LEVELS) {
        s_count[tid] = count[tid];
        s_offset[tid] = offset[tid];
    }
    __syncthreads();
    const uint32_t c0 = s_count[0], c2 = s_count[2], c3 = s_count[3];
    const uint32_t o0 = s_offset[0], o1 = s_offset[1], o2 = s_offset[2], o3 = s_offset[3];
    const uint32_t o4 = s_offset[4], o5 = s_offset[5], o6 = s_offset[6], o7 = s_offset[7];
    const uint32_t last_count = s_count[7];
    uint64_t *rows = coset_smem + (uint64_t)warp * c2 * COSET_WARP_ROW;
    uint64_t *fin = coset_smem + (uint64_t)warps * c2 * COSET_WARP_ROW;
    const uint32_t NONE = 0xffffffffu;

    for (uint64_t first = (uint64_t)blockIdx.x * COSET_TILES_PER_BLOCK; first < num_tiles;
         first += (uint64_t)gridDim.x * COSET_TILES_PER_BLOCK) {
        if (fill_shared) {  // uniform: a kernel argument
            const uint32_t words = warps * c2 * COSET_WARP_ROW + last_count * COSET_TILES_PER_BLOCK;
            for (uint32_t x = tid; x < words; x += blockDim.x) coset_smem[x] = shared_word;
            __syncthreads();
        }
        for (uint32_t i = warp; i < COSET_TILES_PER_BLOCK; i += warps) {
            const uint64_t at = first + i;
            if (at >= num_tiles) break;  // the same for every lane of the warp
            const uint32_t kind = map[at];
            if (kind == COSET_TILE_ZERO) {
                for (uint32_t k = lane; k < last_count; k += 32)
                    fin[(uint64_t)k * COSET_TILES_PER_BLOCK + i] = 0;
                continue;
            }
            const uint64_t base = (at << 8) + 8 * lane;
            uint64_t v[8];
            if (kind == COSET_TILE_MIXED) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint64_t e = base + j;
                    const uint32_t upto = coset_parts_upto(part_off, nparts, e);
                    uint64_t x = 0;
                    if (upto > 0) {
                        const uint32_t p = upto - 1;
                        if (e < part_off[p] + part_len[p]) x = data[part_at[p] + (e - part_off[p])];
                    }
                    v[j] = x;
                }
            } else {
                const uint64_t *src = data + part_at[kind] + (base - part_off[kind]);
#pragma unroll
                for (int j = 0; j < 8; j++) v[j] = src[j];
            }
            // Levels 0-2 in registers, down the class tree.
            for (uint32_t k0 = 0; k0 < c0; k0++) {
                const uint64_t g0 = gamma[o0 + k0];
                uint64_t a[4];
#pragma unroll
                for (int j = 0; j < 4; j++) a[j] = coset_fold(v[2 * j], v[2 * j + 1], g0);
#pragma unroll
                for (int x1 = 0; x1 < 2; x1++) {
                    const uint32_t k1 = child[2 * (o0 + k0) + x1];
                    if (k1 == NONE) continue;
                    const uint64_t g1 = gamma[o1 + k1];
                    const uint64_t b0 = coset_fold(a[0], a[1], g1);
                    const uint64_t b1 = coset_fold(a[2], a[3], g1);
#pragma unroll
                    for (int x2 = 0; x2 < 2; x2++) {
                        const uint32_t k2 = child[2 * (o1 + k1) + x2];
                        if (k2 == NONE) continue;
                        rows[(uint64_t)k2 * COSET_WARP_ROW + lane] =
                            coset_fold(b0, b1, gamma[o2 + k2]);
                    }
                }
            }
            __syncwarp();
            // Levels 3-7: a lane a level-3 class and its subtree.
            for (uint32_t k3 = lane; k3 < c3; k3 += 32) {
                const uint64_t *row = rows + (uint64_t)parent[o3 + k3] * COSET_WARP_ROW;
                const uint64_t g3 = gamma[o3 + k3];
                uint64_t l3[16];
#pragma unroll
                for (int j = 0; j < 16; j++) l3[j] = coset_fold(row[2 * j], row[2 * j + 1], g3);
#pragma unroll
                for (int x4 = 0; x4 < 2; x4++) {
                    const uint32_t k4 = child[2 * (o3 + k3) + x4];
                    if (k4 == NONE) continue;
                    const uint64_t g4 = gamma[o4 + k4];
                    uint64_t l4[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) l4[j] = coset_fold(l3[2 * j], l3[2 * j + 1], g4);
#pragma unroll
                    for (int x5 = 0; x5 < 2; x5++) {
                        const uint32_t k5 = child[2 * (o4 + k4) + x5];
                        if (k5 == NONE) continue;
                        const uint64_t g5 = gamma[o5 + k5];
                        uint64_t l5[4];
#pragma unroll
                        for (int j = 0; j < 4; j++)
                            l5[j] = coset_fold(l4[2 * j], l4[2 * j + 1], g5);
#pragma unroll
                        for (int x6 = 0; x6 < 2; x6++) {
                            const uint32_t k6 = child[2 * (o5 + k5) + x6];
                            if (k6 == NONE) continue;
                            const uint64_t g6 = gamma[o6 + k6];
                            const uint64_t m0 = coset_fold(l5[0], l5[1], g6);
                            const uint64_t m1 = coset_fold(l5[2], l5[3], g6);
#pragma unroll
                            for (int x7 = 0; x7 < 2; x7++) {
                                const uint32_t k7 = child[2 * (o6 + k6) + x7];
                                if (k7 == NONE) continue;
                                fin[(uint64_t)k7 * COSET_TILES_PER_BLOCK + i] =
                                    coset_fold(m0, m1, gamma[o7 + k7]);
                            }
                        }
                    }
                }
            }
            // The next tile's levels 0-2 write the rows again.
            __syncwarp();
        }
        __syncthreads();
        for (uint32_t x = tid; x < last_count * COSET_TILES_PER_BLOCK; x += blockDim.x) {
            const uint32_t k = x / COSET_TILES_PER_BLOCK;
            const uint64_t at = first + x % COSET_TILES_PER_BLOCK;
            if (at < num_tiles) slab[(uint64_t)k * num_tiles + at] = fin[x];
        }
        // The next pass's tiles write `fin` again.
        __syncthreads();
    }
}

// Folds the bits the tile kernel left (`rest` ≤ 5 of them) per coset: one
// warp a value, lane `l` holding slab entry `h·2^rest + l` of the coset's
// class, the pairs a level folds `2^l` lanes apart.
//
// `g[q·2^log_free + h]`, `h < 2^log_free`. `rest_gamma[q·rest + l]` is coset
// `q`'s constant for its `l`-th remaining bit; `slab_of[q]` its class row.
extern "C" __global__ void __launch_bounds__(256)
coset_fold_rest(const uint64_t *__restrict__ slab, uint64_t num_tiles, uint32_t rest,
                uint32_t cosets, const uint32_t *__restrict__ slab_of,
                const uint64_t *__restrict__ rest_gamma, uint32_t log_free,
                uint64_t *__restrict__ g) {
    const uint32_t lane = threadIdx.x & 31;
    // Whole warps stride over the values (blockDim a multiple of 32).
    for (uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
         warp < ((uint64_t)cosets << log_free); warp += ((uint64_t)gridDim.x * blockDim.x) >> 5) {
        const uint64_t q = warp >> log_free;
        const uint64_t h = warp & ((1ull << log_free) - 1);
        const uint64_t *src = slab + (uint64_t)slab_of[q] * num_tiles + (h << rest);
        uint64_t v = lane < (1u << rest) ? src[lane] : 0;
        for (uint32_t l = 0; l < rest; ++l) {
            const uint64_t partner =
                (uint64_t)__shfl_down_sync(0xffffffffu, (unsigned long long)v, 1u << l);
            if ((lane & ((2u << l) - 1)) == 0) v = coset_fold(v, partner, rest_gamma[q * rest + l]);
        }
        if (lane == 0) g[warp] = v;
    }
}

// One level of the Möbius transform over every coset's `2^log_size` values,
// for a level the chunk kernel does not reach: `hi −= lo`, `2^level` apart.
extern "C" __global__ void coset_mobius_level(uint64_t *__restrict__ g, uint64_t pairs,
                                              uint32_t log_size, uint32_t level) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs) return;
    const uint64_t q = idx >> (log_size - 1);
    const uint64_t r = idx & ((1ull << (log_size - 1)) - 1);
    const uint64_t lo = ((r >> level) << (level + 1)) | (r & ((1ull << level) - 1));
    uint64_t *base = g + (q << log_size);
    base[lo + (1ull << level)] = sub(base[lo + (1ull << level)], base[lo]);
}

// One `2^chunk_levels` chunk of a coset's values, in shared memory: the
// Möbius levels below `chunk_levels`, the twist, and the NTT's first
// `chunk_levels` stages.
//
// After the Möbius transform position `h` holds the coefficient of
// `x^bitrev_L(h)` — the input order a decimation-in-time NTT takes — so the
// twist multiplies it by `w^bitrev_L(h)`, `w = twist[q] = ω^c`, and the stages
// run in place. `twiddles[j] = ζ^j`, `j < 2^(log_size-1)`. One thread a pair.
extern "C" __global__ void coset_chunk(uint64_t *__restrict__ g, uint32_t log_size,
                                       uint32_t chunk_levels,
                                       const uint64_t *__restrict__ twist,
                                       const uint64_t *__restrict__ twiddles) {
    extern __shared__ uint64_t coset_chunk_smem[];
    uint64_t *x = coset_chunk_smem;
    const uint32_t tid = threadIdx.x;
    const uint32_t half = 1u << (chunk_levels - 1);
    const uint64_t chunks = 1ull << (log_size - chunk_levels);
    const uint64_t q = blockIdx.x / chunks;
    const uint64_t at = (blockIdx.x % chunks) << chunk_levels;
    uint64_t *base = g + (q << log_size) + at;
    x[tid] = base[tid];
    x[tid + half] = base[tid + half];
    __syncthreads();

    for (uint32_t l = 0; l < chunk_levels; ++l) {
        const uint32_t lo = ((tid >> l) << (l + 1)) | (tid & ((1u << l) - 1));
        x[lo + (1u << l)] = sub(x[lo + (1u << l)], x[lo]);
        __syncthreads();
    }

    const uint64_t w = twist[q];
    for (uint32_t e = tid; e < 2 * half; e += half) {
        const uint64_t i = __brevll(at + e) >> (64 - log_size);
        x[e] = mul(x[e], coset_pow(w, i));
    }
    __syncthreads();

    for (uint32_t s = 1; s <= chunk_levels; ++s) {
        const uint32_t h = 1u << (s - 1);
        const uint32_t i0 = ((tid >> (s - 1)) << s) | (tid & (h - 1));
        const uint64_t tw = twiddles[(uint64_t)(tid & (h - 1)) << (log_size - s)];
        const uint64_t u = x[i0];
        const uint64_t v = mul(x[i0 + h], tw);
        x[i0] = add(u, v);
        x[i0 + h] = sub(u, v);
        __syncthreads();
    }

    base[tid] = x[tid];
    base[tid + half] = x[tid + half];
}

// One NTT stage `s` (pairs `2^(s-1)` apart) over every coset's values, for a
// stage past the chunk kernel's.
extern "C" __global__ void coset_ntt_stage(uint64_t *__restrict__ g, uint64_t pairs,
                                           uint32_t log_size, uint32_t s,
                                           const uint64_t *__restrict__ twiddles) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs) return;
    const uint64_t q = idx >> (log_size - 1);
    const uint64_t r = idx & ((1ull << (log_size - 1)) - 1);
    const uint64_t h = 1ull << (s - 1);
    const uint64_t j = r & (h - 1);
    const uint64_t i0 = ((r >> (s - 1)) << s) | j;
    uint64_t *base = g + (q << log_size);
    const uint64_t u = base[i0];
    const uint64_t v = mul(base[i0 + h], twiddles[j << (log_size - s)]);
    base[i0] = add(u, v);
    base[i0 + h] = sub(u, v);
}

// The coset's values, in domain order (`g[q][u]` = the codeword at
// `c + u·2^(D-L)`), written in the order its kept subtree's leaves take them:
// leaf `r` (position `r` under the node) is `j = c + bitrev_kept(r)·2^(D-L)`,
// and its `2^fold` values are `u = bitrev_kept(r) + t·2^kept`, `t` ascending.
// `stride == 0`: leaf-major, leaf `r` of coset `q` at `(q·2^kept + r)·2^fold`.
// Otherwise strided as the coset leaf kernels read a codeword: value `t` of
// gathered leaf `q·2^kept + r` at `(q·2^kept + r) + t·stride`.
extern "C" __global__ void coset_leaf_order(const uint64_t *__restrict__ g, uint64_t total,
                                            uint32_t log_size, uint32_t kept, uint64_t stride,
                                            uint64_t *__restrict__ out) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint64_t q = idx >> log_size;
    const uint64_t u = idx & ((1ull << log_size) - 1);
    const uint64_t low = u & ((1ull << kept) - 1);
    const uint64_t r = kept == 0 ? 0 : __brevll(low) >> (64 - kept);
    const uint64_t t = u >> kept;
    if (stride == 0) {
        out[(q << log_size) | (r << (log_size - kept)) | t] = g[idx];
    } else {
        out[((q << kept) | r) + t * stride] = g[idx];
    }
}
