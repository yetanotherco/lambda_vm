/*
 * Known-answer test of liblambda_accel.a, run under the LambdaVM executor
 * (`cli execute selftest.elf`). Every vector in vectors.h (gen_vectors.py) goes
 * through its zkvm_* function; the run halts with exit code 0 when all match,
 * else with 1000 * family + index of the first mismatch (families numbered as
 * below, from 1). The hashes also run on an unaligned copy of the input, and
 * Keccak once more through zkvm_keccak_f1600 in a software sponge.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zkvm_accelerators.h"
#include "vectors.h"

static __attribute__((noreturn)) void halt(long code) {
    register long a0 __asm__("a0") = code;
    register long a7 __asm__("a7") = 93;
    __asm__ volatile("ecall" : : "r"(a0), "r"(a7) : "memory");
    for (;;) {
    }
}

static long first_fail;
static long checks;

static void check(int family, int idx, int cond) {
    ++checks;
    if (!cond && first_fail == 0) first_fail = 1000L * family + idx;
}

static int eq(const uint8_t* a, const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) return 0;
    return 1;
}

static void copy(uint8_t* d, const uint8_t* s, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
}

static uint8_t scratch[4096 + 8] __attribute__((aligned(8)));

typedef zkvm_status (*hash_fn)(const uint8_t*, size_t, zkvm_bytes_32*);

static void hashes(int family, const vec_t* v, int n, hash_fn f) {
    for (int i = 0; i < n; ++i) {
        zkvm_bytes_32 out;
        check(family, i, f(v[i].in, v[i].in_len, &out) == ZKVM_EOK && eq(out.data, v[i].out, 32));
        // The same bytes at an odd address.
        copy(scratch + 1, v[i].in, v[i].in_len);
        zkvm_bytes_32 out2;
        check(family, i, f(scratch + 1, v[i].in_len, &out2) == ZKVM_EOK && eq(out2.data, v[i].out, 32));
    }
}

/* Keccak-256 as a sponge over zkvm_keccak_f1600. */
static void sw_keccak(const uint8_t* m, size_t n, uint8_t out[32]) {
    uint64_t st[25] = {0};
    uint8_t* sb = (uint8_t*)st;
    const size_t rate = 136;
    for (; n >= rate; m += rate, n -= rate) {
        for (size_t i = 0; i < rate; ++i) sb[i] ^= m[i];
        zkvm_keccak_f1600(st);
    }
    for (size_t i = 0; i < n; ++i) sb[i] ^= m[i];
    sb[n] ^= 0x01;
    sb[rate - 1] ^= 0x80;
    zkvm_keccak_f1600(st);
    copy(out, sb, 32);
}

/* A status of EOK with `out_len` bytes of result equal to v->out, or EFAIL
 * for a refused vector. */
static int result_ok(const vec_t* v, zkvm_status st, const uint8_t* out) {
    if (!v->ok) return st == ZKVM_EFAIL;
    return st == ZKVM_EOK && eq(out, v->out, v->out_len);
}

/* A check's answer: EOK with *verified == out[0], or EFAIL for a refused vector. */
static int verdict_ok(const vec_t* v, zkvm_status st, bool verified) {
    if (!v->ok) return st == ZKVM_EFAIL && !verified;
    return st == ZKVM_EOK && verified == (v->out[0] != 0);
}

static uint64_t rd32le(const uint8_t* p) {
    return (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16 | (uint64_t)p[3] << 24;
}

int main(void) {
    hashes(1, VEC_KECCAK, N_KECCAK, zkvm_keccak256);
    for (int i = 0; i < N_KECCAK; ++i) {
        uint8_t out[32];
        sw_keccak(VEC_KECCAK[i].in, VEC_KECCAK[i].in_len, out);
        check(1, 100 + i, eq(out, VEC_KECCAK[i].out, 32));
    }
    hashes(2, VEC_SHA256, N_SHA256, zkvm_sha256);
    hashes(3, VEC_RIPEMD160, N_RIPEMD160, zkvm_ripemd160);

    for (int i = 0; i < N_ECRECOVER; ++i) {
        const vec_t* v = &VEC_ECRECOVER[i];
        zkvm_secp256k1_hash msg;
        zkvm_secp256k1_signature sig;
        zkvm_secp256k1_pubkey pk;
        copy(msg.data, v->in, 32);
        copy(sig.data, v->in + 32, 64);
        zkvm_status st = zkvm_secp256k1_ecrecover(&msg, &sig, v->in[96], &pk);
        check(4, i, result_ok(v, st, pk.data));
    }

    for (int i = 0; i < N_P256; ++i) {
        const vec_t* v = &VEC_P256[i];
        zkvm_secp256r1_hash msg;
        zkvm_secp256r1_signature sig;
        zkvm_secp256r1_pubkey pk;
        copy(msg.data, v->in, 32);
        copy(sig.data, v->in + 32, 64);
        copy(pk.data, v->in + 96, 64);
        bool ok = !(v->out[0]);
        zkvm_status st = zkvm_secp256r1_verify(&msg, &sig, &pk, &ok);
        check(5, i, verdict_ok(v, st, ok));
    }

    for (int i = 0; i < N_MODEXP; ++i) {
        const vec_t* v = &VEC_MODEXP[i];
        size_t bl = rd32le(v->in), el = rd32le(v->in + 4), ml = rd32le(v->in + 8);
        const uint8_t* b = v->in + 12;
        zkvm_status st = zkvm_modexp(b, bl, b + bl, el, b + bl + el, ml, scratch);
        check(6, i, result_ok(v, st, scratch) && v->out_len == ml);
    }

    for (int i = 0; i < N_BN_ADD; ++i) {
        const vec_t* v = &VEC_BN_ADD[i];
        zkvm_bn254_g1_point r;
        zkvm_status st = zkvm_bn254_g1_add((const zkvm_bn254_g1_point*)v->in,
                                           (const zkvm_bn254_g1_point*)(v->in + 64), &r);
        check(7, i, result_ok(v, st, r.data));
    }
    for (int i = 0; i < N_BN_MUL; ++i) {
        const vec_t* v = &VEC_BN_MUL[i];
        zkvm_bn254_g1_point r;
        zkvm_status st = zkvm_bn254_g1_mul((const zkvm_bn254_g1_point*)v->in,
                                           (const zkvm_bn254_scalar*)(v->in + 64), &r);
        check(8, i, result_ok(v, st, r.data));
    }
    for (int i = 0; i < N_BN_PAIRING; ++i) {
        const vec_t* v = &VEC_BN_PAIRING[i];
        bool ok = !(v->ok && v->out[0]);
        zkvm_status st = zkvm_bn254_pairing((const zkvm_bn254_pairing_pair*)v->in, v->in_len / 192, &ok);
        check(9, i, verdict_ok(v, st, ok));
    }

    for (int i = 0; i < N_BLS_G1ADD; ++i) {
        const vec_t* v = &VEC_BLS_G1ADD[i];
        zkvm_bls12_381_g1_point r;
        zkvm_status st = zkvm_bls12_g1_add((const zkvm_bls12_381_g1_point*)v->in,
                                           (const zkvm_bls12_381_g1_point*)(v->in + 96), &r);
        check(10, i, result_ok(v, st, r.data));
    }
    for (int i = 0; i < N_BLS_G2ADD; ++i) {
        const vec_t* v = &VEC_BLS_G2ADD[i];
        zkvm_bls12_381_g2_point r;
        zkvm_status st = zkvm_bls12_g2_add((const zkvm_bls12_381_g2_point*)v->in,
                                           (const zkvm_bls12_381_g2_point*)(v->in + 192), &r);
        check(11, i, result_ok(v, st, r.data));
    }
    for (int i = 0; i < N_BLS_G1MSM; ++i) {
        const vec_t* v = &VEC_BLS_G1MSM[i];
        zkvm_bls12_381_g1_point r;
        zkvm_status st = zkvm_bls12_g1_msm((const zkvm_bls12_381_g1_msm_pair*)v->in, v->in_len / 128, &r);
        check(12, i, result_ok(v, st, r.data));
    }
    for (int i = 0; i < N_BLS_G2MSM; ++i) {
        const vec_t* v = &VEC_BLS_G2MSM[i];
        zkvm_bls12_381_g2_point r;
        zkvm_status st = zkvm_bls12_g2_msm((const zkvm_bls12_381_g2_msm_pair*)v->in, v->in_len / 224, &r);
        check(13, i, result_ok(v, st, r.data));
    }
    for (int i = 0; i < N_BLS_PAIRING; ++i) {
        const vec_t* v = &VEC_BLS_PAIRING[i];
        bool ok = !(v->ok && v->out[0]);
        zkvm_status st = zkvm_bls12_pairing((const zkvm_bls12_381_pairing_pair*)v->in, v->in_len / 288, &ok);
        check(14, i, verdict_ok(v, st, ok));
    }
    for (int i = 0; i < N_BLS_MAP_G1; ++i) {
        const vec_t* v = &VEC_BLS_MAP_G1[i];
        zkvm_bls12_381_g1_point r;
        zkvm_status st = zkvm_bls12_map_fp_to_g1((const zkvm_bls12_381_fp*)v->in, &r);
        check(15, i, result_ok(v, st, r.data));
    }
    for (int i = 0; i < N_BLS_MAP_G2; ++i) {
        const vec_t* v = &VEC_BLS_MAP_G2[i];
        zkvm_bls12_381_g2_point r;
        zkvm_status st = zkvm_bls12_map_fp2_to_g2((const zkvm_bls12_381_fp2*)v->in, &r);
        check(16, i, result_ok(v, st, r.data));
    }

    for (int i = 0; i < N_KZG; ++i) {
        const vec_t* v = &VEC_KZG[i];
        bool ok = !(v->ok && v->out[0]);
        zkvm_status st = zkvm_kzg_point_eval((const zkvm_kzg_commitment*)v->in,
                                             (const zkvm_kzg_field_element*)(v->in + 48),
                                             (const zkvm_kzg_field_element*)(v->in + 80),
                                             (const zkvm_kzg_proof*)(v->in + 112), &ok);
        check(17, i, verdict_ok(v, st, ok));
    }

    for (int i = 0; i < N_BLAKE2F; ++i) {
        const vec_t* v = &VEC_BLAKE2F[i];
        zkvm_blake2f_state h;
        copy(h.data, v->in + 4, 64);
        zkvm_status st = zkvm_blake2f((uint32_t)rd32le(v->in), &h, (const zkvm_blake2f_message*)(v->in + 68),
                                      (const zkvm_blake2f_offset*)(v->in + 196), v->in[212]);
        check(18, i, result_ok(v, st, h.data));
    }

    return first_fail ? (int)first_fail : (checks > 0 ? 0 : 999);
}

void _start(void) {
    lambda_accel_init();
    halt(main());
}
