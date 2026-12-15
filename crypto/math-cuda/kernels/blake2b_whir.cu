// PoC (zf/blake2b-cuda): the WHIR base proof's BLAKE2b kernels, the twins of
// `blake3_whir.cu` under the `blake2b-256` / `blake2b-320` features.
//
// BLAKE2b per RFC 7693: 64-bit words, 12 rounds, 128-byte blocks, no key, the
// digest length `B2_OUTLEN` (32 or 40) in the parameter block (NOT a
// truncation of BLAKE2b-512). Compiled twice by build.rs, once per length.
//
// THE BYTES are the host's `FieldElementVectorBackend<_, Blake2b<U32|U40>, N>`:
// a leaf hashes its values' canonical big-endian bytes, a parent its two
// N-byte children, a joint leaf the 64-byte prefix
// (`blake3_joint::joint_leaf_prefix`) and then the values
// (`multilinear::whir_hash::joint_leaf` under the feature).
//
// A Goldilocks value's eight big-endian bytes, read as BLAKE2b's little-endian
// message word, are `bswap64(canonical)`: one value is one message word, so
// every message here is a whole number of words and the hash works at word
// granularity (the byte-granular `b2w_hash_bytes_probe` is for the KATs).
//
// Node layout: the host's binary heap, N bytes a node (N = B2_OUTLEN). A node
// at `i * 40` is 8-byte aligned (cuMemAlloc is 256-aligned), so the u64
// loads and stores are safe at both lengths.

#include <cstdint>
#include "goldilocks.cuh"
// The extension's coordinates a value (3, or 4 under `ext4`): the same
// `EXT_DEGREE` the BLAKE3 twin (`b3w_leaves_ext3_coset`) strides by.
#include "extension.cuh"

#ifndef B2_OUTLEN
#define B2_OUTLEN 32
#endif
static_assert(B2_OUTLEN == 32 || B2_OUTLEN == 40, "BLAKE2b-256 or BLAKE2b-320");
#define B2_OUTWORDS (B2_OUTLEN / 8)

__device__ __constant__ uint64_t B2_IV[8] = {
    0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull,
    0xa54ff53a5f1d36f1ull, 0x510e527fade682d1ull, 0x9b05688c2b3e6c1full,
    0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull};

__device__ __forceinline__ uint64_t b2_rotr(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64 - n));
}

__device__ __forceinline__ uint64_t b2_bswap64(uint64_t x) {
    uint32_t hi = (uint32_t)(x >> 32), lo = (uint32_t)x;
    return ((uint64_t)__byte_perm(lo, 0, 0x0123) << 32) | (uint64_t)__byte_perm(hi, 0, 0x0123);
}

#define B2_G(a, b, c, d, x, y)                 \
    do {                                       \
        v[a] = v[a] + v[b] + (x);              \
        v[d] = b2_rotr(v[d] ^ v[a], 32);       \
        v[c] = v[c] + v[d];                    \
        v[b] = b2_rotr(v[b] ^ v[c], 24);       \
        v[a] = v[a] + v[b] + (y);              \
        v[d] = b2_rotr(v[d] ^ v[a], 16);       \
        v[c] = v[c] + v[d];                    \
        v[b] = b2_rotr(v[b] ^ v[c], 63);       \
    } while (0)

#define B2_ROUND(s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15) \
    do {                                                                               \
        B2_G(0, 4, 8, 12, m[s0], m[s1]);                                               \
        B2_G(1, 5, 9, 13, m[s2], m[s3]);                                               \
        B2_G(2, 6, 10, 14, m[s4], m[s5]);                                              \
        B2_G(3, 7, 11, 15, m[s6], m[s7]);                                              \
        B2_G(0, 5, 10, 15, m[s8], m[s9]);                                              \
        B2_G(1, 6, 11, 12, m[s10], m[s11]);                                            \
        B2_G(2, 7, 8, 13, m[s12], m[s13]);                                             \
        B2_G(3, 4, 9, 14, m[s14], m[s15]);                                             \
    } while (0)

// F(h, m, t, f): RFC 7693 section 3.2, the counter's high word 0 (no message
// here reaches 2^64 bytes).
__device__ __forceinline__ void b2_compress(uint64_t h[8], const uint64_t m[16], uint64_t t,
                                            bool last) {
    uint64_t v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = h[i];
        v[i + 8] = B2_IV[i];
    }
    v[12] ^= t;
    if (last) v[14] = ~v[14];
    B2_ROUND(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    B2_ROUND(14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3);
    B2_ROUND(11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4);
    B2_ROUND(7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8);
    B2_ROUND(9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13);
    B2_ROUND(2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9);
    B2_ROUND(12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11);
    B2_ROUND(13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10);
    B2_ROUND(6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5);
    B2_ROUND(10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0);
    B2_ROUND(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    B2_ROUND(14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3);
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

// h0 = IV with the parameter block's first word: digest length, no key,
// fanout 1, depth 1.
__device__ __forceinline__ void b2_init(uint64_t h[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = B2_IV[i];
    h[0] ^= 0x01010000ull ^ (uint64_t)B2_OUTLEN;
}

__device__ __forceinline__ uint64_t b2_word_of_felt(uint64_t raw) {
    return b2_bswap64(goldilocks::canonical(raw));
}

// A word-granular BLAKE2b chain. A FULL block is held, not compressed: only a
// further word proves it was not the last (the last block carries the final
// flag), so `push` compresses on the next word, never on filling. The empty
// message is one all-zero block with t = 0.
struct B2Chain {
    uint64_t h[8];
    uint64_t m[16];
    uint32_t nw;  // words in the pending block, 0..=16
    uint64_t t;   // bytes compressed before the pending block

    __device__ __forceinline__ void clear_block() {
#pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = 0;
        nw = 0;
    }
    __device__ __forceinline__ void init() {
        b2_init(h);
        clear_block();
        t = 0;
    }
    __device__ __forceinline__ void push(uint64_t w) {
        if (nw == 16) {
            t += 128;
            b2_compress(h, m, t, false);
            clear_block();
        }
        m[nw++] = w;
    }
    __device__ __forceinline__ void push_felt(uint64_t raw) { push(b2_word_of_felt(raw)); }
    // The digest's words: h after the final compression, little-endian bytes.
    __device__ __forceinline__ void finalize(uint8_t *dst) {
        b2_compress(h, m, t + 8ull * nw, true);
        uint64_t *w = reinterpret_cast<uint64_t *>(dst);
#pragma unroll
        for (int i = 0; i < B2_OUTWORDS; ++i) w[i] = h[i];
    }
};

// ---------------------------------------------------------------------------
// Leaves (twins of `b3w_leaves_*`, same arguments)
// ---------------------------------------------------------------------------

extern "C" __global__ void b2w_leaves_base_coset(const uint64_t *__restrict__ codeword,
                                                 uint64_t num_leaves, uint64_t block,
                                                 uint8_t *__restrict__ out) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_leaves) return;
    B2Chain h;
    h.init();
    for (uint64_t t = 0; t < block; ++t) h.push_felt(codeword[tid + t * num_leaves]);
    h.finalize(out + tid * B2_OUTLEN);
}

extern "C" __global__ void b2w_leaves_base_coset_rev(const uint64_t *__restrict__ codeword,
                                                     uint64_t num_leaves, uint64_t block,
                                                     uint32_t leaf_bits,
                                                     uint8_t *__restrict__ out) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_leaves) return;
    B2Chain h;
    h.init();
    for (uint64_t t = 0; t < block; ++t) h.push_felt(codeword[tid + t * num_leaves]);
    uint64_t at = leaf_bits == 0 ? tid : (__brevll(tid) >> (64 - leaf_bits));
    h.finalize(out + at * B2_OUTLEN);
}

extern "C" __global__ void b2w_leaves_ext3_coset(const uint64_t *__restrict__ codeword,
                                                 uint64_t num_leaves, uint64_t block,
                                                 uint8_t *__restrict__ out) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_leaves) return;
    B2Chain h;
    h.init();
    for (uint64_t t = 0; t < block; ++t) {
        const uint64_t *at = codeword + (tid + t * num_leaves) * EXT_DEGREE;
#pragma unroll
        for (int k = 0; k < EXT_DEGREE; ++k) h.push_felt(at[k]);
    }
    h.finalize(out + tid * B2_OUTLEN);
}

// The joint leaf's 64-byte prefix as eight message words: `0xFF` x 8, the
// domain "LAMBDAVM_WHIR_JOINT_LEAF", then the values' byte count, `blocks`,
// the values a block and the bytes a value, each a big-endian u64
// (`blake3_joint::joint_leaf_prefix`).
__device__ __forceinline__ void b2w_push_joint_prefix(B2Chain &h, uint64_t blocks,
                                                      uint32_t log_block) {
    const uint64_t per_block = 1ull << log_block;
    h.push(0xFFFFFFFFFFFFFFFFull);
    h.push(0x4d564144424d414cull);  // "LAMBDAVM"
    h.push(0x4f4a5f524948575full);  // "_WHIR_JO"
    h.push(0x4641454c5f544e49ull);  // "INT_LEAF"
    h.push(b2_bswap64(blocks * per_block * 8));
    h.push(b2_bswap64(blocks));
    h.push(b2_bswap64(per_block));
    h.push(b2_bswap64(8));
}

extern "C" __global__ void b2w_leaves_base_coset_joint(
    const uint64_t *__restrict__ cw0, const uint64_t *__restrict__ cw1,
    const uint64_t *__restrict__ cw2, const uint64_t *__restrict__ cw3, uint64_t blocks,
    uint64_t num_leaves, uint32_t log_block, uint32_t leaf_bits, uint8_t *__restrict__ out) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_leaves) return;
    B2Chain h;
    h.init();
    b2w_push_joint_prefix(h, blocks, log_block);
    const uint64_t per_block = 1ull << log_block;
    for (uint64_t p = 0; p < blocks; ++p) {
        const uint64_t *cw = p == 0 ? cw0 : (p == 1 ? cw1 : (p == 2 ? cw2 : cw3));
        for (uint64_t t = 0; t < per_block; ++t) h.push_felt(cw[tid + t * num_leaves]);
    }
    const uint64_t at = leaf_bits == 0 ? tid : (__brevll(tid) >> (64 - leaf_bits));
    h.finalize(out + at * B2_OUTLEN);
}

// `b2w_leaves_base_coset_joint` one codeword at a time. BLAKE2b's chain is
// h (8 words), the pending block (16 words) and the counter, more than a
// node's slot, so it lives in `state` (B2W_STATE_WORDS u64 a leaf, indexed by
// `tid`); the counter is derived from `step`. The last step writes the digest
// at the leaf's slot.
#define B2W_STATE_WORDS 25
extern "C" __global__ void b2w_leaves_base_coset_joint_step(
    const uint64_t *__restrict__ cw, uint64_t blocks, uint64_t step, uint64_t num_leaves,
    uint32_t log_block, uint32_t leaf_bits, uint8_t *__restrict__ out,
    uint64_t *__restrict__ state) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_leaves) return;
    uint64_t *st = state + tid * B2W_STATE_WORDS;
    B2Chain h;
    if (step == 0) {
        h.init();
        b2w_push_joint_prefix(h, blocks, log_block);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) h.h[i] = st[i];
#pragma unroll
        for (int i = 0; i < 16; ++i) h.m[i] = st[8 + i];
        const uint64_t s = st[24];
        h.nw = (uint32_t)(s & 0xFF);
        h.t = s >> 8;
    }
    const uint64_t per_block = 1ull << log_block;
    for (uint64_t t = 0; t < per_block; ++t) h.push_felt(cw[tid + t * num_leaves]);
    if (step + 1 < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = h.h[i];
#pragma unroll
        for (int i = 0; i < 16; ++i) st[8 + i] = h.m[i];
        st[24] = (h.t << 8) | (uint64_t)h.nw;
    } else {
        const uint64_t at = leaf_bits == 0 ? tid : (__brevll(tid) >> (64 - leaf_bits));
        h.finalize(out + at * B2_OUTLEN);
    }
}

// ---------------------------------------------------------------------------
// Parents (twins of `blake3_merkle_level` / `blake3_merkle_tail`)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void b2w_hash_parent(uint8_t *nodes, uint64_t parent_begin,
                                                uint64_t n_pairs, uint64_t tid) {
    const uint64_t *left = reinterpret_cast<const uint64_t *>(
        nodes + (parent_begin + n_pairs + 2 * tid) * B2_OUTLEN);
    uint64_t m[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = 0;
    // The two children are adjacent: 2 * B2_OUTWORDS consecutive words.
#pragma unroll
    for (int i = 0; i < 2 * B2_OUTWORDS; ++i) m[i] = left[i];
    uint64_t h[8];
    b2_init(h);
    b2_compress(h, m, 2 * B2_OUTLEN, true);
    uint64_t *dst = reinterpret_cast<uint64_t *>(nodes + (parent_begin + tid) * B2_OUTLEN);
#pragma unroll
    for (int i = 0; i < B2_OUTWORDS; ++i) dst[i] = h[i];
}

extern "C" __global__ void b2w_merkle_level(uint8_t *nodes, uint64_t parent_begin,
                                            uint64_t n_pairs) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_pairs) return;
    b2w_hash_parent(nodes, parent_begin, n_pairs, tid);
}

extern "C" __global__ void b2w_merkle_tail(uint8_t *nodes, uint64_t level_begin) {
    uint64_t lb = level_begin;
    while (lb != 0) {
        uint64_t nb = lb / 2;
        uint64_t n_pairs = lb - nb;
        for (uint64_t tid = threadIdx.x; tid < n_pairs; tid += blockDim.x) {
            b2w_hash_parent(nodes, nb, n_pairs, tid);
        }
        __syncthreads();
        lb = nb;
    }
}

// Merkle paths at this module's node width (twin of `merkle_gather_paths`):
// `out[(q * depth + level) * N ..]` is query q's level-th sibling.
extern "C" __global__ void b2w_gather_paths(const uint8_t *nodes, const uint32_t *positions,
                                            uint32_t num_queries, uint64_t leaves_len,
                                            uint32_t depth, uint8_t *out) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= num_queries) return;
    uint64_t node = (uint64_t)positions[q] + leaves_len - 1;
    for (uint32_t level = 0; level < depth; ++level) {
        uint64_t sib = (node & 1ull) ? (node + 1ull) : (node - 1ull);
        const uint64_t *src = reinterpret_cast<const uint64_t *>(nodes + sib * B2_OUTLEN);
        uint64_t *dst =
            reinterpret_cast<uint64_t *>(out + ((uint64_t)q * depth + level) * B2_OUTLEN);
#pragma unroll
        for (int i = 0; i < B2_OUTWORDS; ++i) dst[i] = src[i];
        node = (node & 1ull) ? (node >> 1) : ((node - 1ull) >> 1);
    }
}

// ---------------------------------------------------------------------------
// The proof-of-work nonce search (twin of `b3w_grind_search`).
//
// The host predicate hashes the 40 bytes `inner_hash || nonce.to_be_bytes()`
// under the transcript digest and compares its first eight bytes, read
// big-endian, with `limit`. Under BLAKE2b-320 the transcript digest is
// `Blake2b320Sponge`, whose output is the first 32 bytes of a BLAKE2b-320
// digest: the first eight bytes are the same, so one kernel per length. The
// inner hash comes as four little-endian lanes: exactly message words 0..4;
// the nonce's big-endian bytes are word 4.
// ---------------------------------------------------------------------------
extern "C" __global__ void b2w_grind_search(const uint64_t *inner_lanes, uint64_t limit,
                                            uint64_t base, uint64_t count,
                                            volatile unsigned long long *result) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint64_t inner[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) inner[i] = inner_lanes[i];
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t nonce = base + i;
        if (nonce < base) break;
        if (nonce >= (uint64_t)*result) break;
        uint64_t m[16];
#pragma unroll
        for (int k = 0; k < 4; ++k) m[k] = inner[k];
        m[4] = b2_bswap64(nonce);
#pragma unroll
        for (int k = 5; k < 16; ++k) m[k] = 0;
        uint64_t h[8];
        b2_init(h);
        b2_compress(h, m, 40, true);
        uint64_t head = b2_bswap64(h[0]);
        if (head < limit) atomicMin((unsigned long long *)result, (unsigned long long)nonce);
    }
}

// ---------------------------------------------------------------------------
// Probes (KATs only)
// ---------------------------------------------------------------------------

// BLAKE2b over `len` arbitrary bytes, one thread.
extern "C" __global__ void b2w_hash_bytes_probe(const uint8_t *data, uint64_t len,
                                                uint8_t *out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t h[8];
    b2_init(h);
    uint64_t off = 0;
    // Every block but the last is full; the last holds 1..=128 bytes (0 only
    // for the empty message).
    while (len - off > 128) {
        uint64_t m[16];
        for (int i = 0; i < 16; ++i) {
            uint64_t w = 0;
            for (int b = 0; b < 8; ++b) w |= (uint64_t)data[off + 8 * i + b] << (8 * b);
            m[i] = w;
        }
        off += 128;
        b2_compress(h, m, off, false);
    }
    uint64_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = 0;
    for (uint64_t k = 0; off + k < len; ++k) m[k / 8] |= (uint64_t)data[off + k] << (8 * (k % 8));
    b2_compress(h, m, len, true);
    for (int i = 0; i < B2_OUTLEN; ++i) out[i] = (uint8_t)(h[i / 8] >> (8 * (i % 8)));
}

// This module's digest length: the loader checks it against the build's node.
extern "C" __global__ void b2w_outlen_probe(uint32_t *out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = (uint32_t)B2_OUTLEN;
}
