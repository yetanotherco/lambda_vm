/*
 * Known-answer test of zkvm_evm_jumpdest_bitmap (ECALL -23), apart from
 * selftest.c because it needs an executor with that call. Exit code 0 when
 * every bitmap matches vectors_jumpdest.h (each word written, bytes past the
 * code ignored) and the refusals return ZKVM_EFAIL with nothing written; else
 * 10000 * case + index of the first mismatch.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zkvm_evm.h"
#include "vectors_jumpdest.h"

static __attribute__((noreturn)) void halt(long code) {
    register long a0 __asm__("a0") = code;
    register long a7 __asm__("a7") = 93;
    __asm__ volatile("ecall" : : "r"(a0), "r"(a7) : "memory");
    for (;;) {
    }
}

static long first_fail;

static void check(int kind, int idx, int cond) {
    if (!cond && first_fail == 0) first_fail = 10000L * kind + idx;
}

static uint64_t bitmap[64];
static uint8_t code[2048] __attribute__((aligned(8)));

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
    // Refusals: nothing written, EFAIL.
    const vec_t* v = &VEC_JUMPDEST[N_JUMPDEST - 1];
    for (size_t i = 0; i < v->in_len; ++i) code[1 + i] = v->in[i];
    fill(7);
    check(2, 0, zkvm_evm_jumpdest_bitmap(v->in, 0, bitmap) == ZKVM_EFAIL && bitmap[0] == 7);
    check(2, 1, zkvm_evm_jumpdest_bitmap(code + 1, v->in_len, bitmap) == ZKVM_EFAIL && bitmap[0] == 7);
    check(2, 2, zkvm_evm_jumpdest_bitmap(v->in, v->in_len, (uint64_t*)((uint8_t*)bitmap + 4)) == ZKVM_EFAIL &&
                    bitmap[0] == 7 && bitmap[1] == 7);
    check(2, 3, zkvm_evm_jumpdest_bitmap(code, (1u << 17) + 1, bitmap) == ZKVM_EFAIL && bitmap[0] == 7);
    return (int)first_fail;
}

void _start(void) {
    lambda_accel_init();
    halt(main());
}
