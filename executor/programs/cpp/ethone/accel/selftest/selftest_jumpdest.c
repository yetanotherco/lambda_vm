/*
 * Known-answer test of zkvm_evm_jumpdest_bitmap (ECALL -23), apart from
 * selftest.c because it needs an executor with that call. Exit code 0 when
 * every bitmap matches vectors_jumpdest.h (each word written, bytes past the
 * code ignored), a code above the call's 128 KiB gets the same bitmap in
 * software, and the refusals (size 0, unaligned) return ZKVM_EFAIL with nothing
 * written; else 10000 * case + index of the first mismatch.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zkvm_evm.h"
#include "vectors_jumpdest.h"

static long first_fail;

static void check(int kind, int idx, int cond) {
    if (!cond && first_fail == 0) first_fail = 10000L * kind + idx;
}

#define BIG ((1u << 17) + 1)
static uint64_t bitmap[(BIG + 63) / 64 + 1];
static uint8_t code[BIG + 8] __attribute__((aligned(8)));

static void fill(uint64_t v) {
    for (size_t i = 0; i < sizeof bitmap / sizeof bitmap[0]; ++i) bitmap[i] = v;
}

static int eq(const uint8_t* a, const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) return 0;
    return 1;
}

int main(void) {
    for (int i = 0; i < N_JUMPDEST; ++i) {
        const vec_t* v = &VEC_JUMPDEST[i];
        size_t words = v->out_len / 8;
        fill(0xAAAAAAAAAAAAAAAAull);
        zkvm_status st = zkvm_evm_jumpdest_bitmap(v->in, v->in_len, bitmap);
        check(1, i, st == ZKVM_EOK && eq((const uint8_t*)bitmap, v->out, v->out_len) &&
                        bitmap[words] == 0xAAAAAAAAAAAAAAAAull);
    }
    // Above the call's limit: the 1000 random bytes (PUSH data with JUMPDEST
    // bytes in it), then STOP bytes with JUMPDESTs at 70000 and at the last
    // byte, in software.
    const vec_t* v = &VEC_JUMPDEST[6];
    for (size_t i = 0; i < v->in_len; ++i) code[i] = v->in[i];
    code[70000] = 0x5b;
    code[BIG - 1] = 0x5b;
    fill(0xAAAAAAAAAAAAAAAAull);
    zkvm_status st = zkvm_evm_jumpdest_bitmap(code, BIG, bitmap);
    int ok = v->in_len == 1000 && st == ZKVM_EOK && eq((const uint8_t*)bitmap, v->out, v->out_len);
    for (size_t w = v->out_len / 8; w < (BIG + 63) / 64; ++w) {
        uint64_t want = 0;
        if (w == 70000 / 64) want = 1ull << (70000 % 64);
        if (w == (BIG - 1) / 64) want = 1ull << ((BIG - 1) % 64);
        ok = ok && bitmap[w] == want;
    }
    check(2, 0, ok && bitmap[(BIG + 63) / 64] == 0xAAAAAAAAAAAAAAAAull);
    // Refusals: nothing written, EFAIL.
    fill(7);
    check(3, 0, zkvm_evm_jumpdest_bitmap(v->in, 0, bitmap) == ZKVM_EFAIL && bitmap[0] == 7);
    check(3, 1, zkvm_evm_jumpdest_bitmap(code + 1, v->in_len, bitmap) == ZKVM_EFAIL && bitmap[0] == 7);
    check(3, 2, zkvm_evm_jumpdest_bitmap(v->in, v->in_len, (uint64_t*)((uint8_t*)bitmap + 4)) == ZKVM_EFAIL &&
                    bitmap[0] == 7 && bitmap[1] == 7);
    return (int)first_fail;
}
