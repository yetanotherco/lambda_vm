// accel.cpp: the EF zkVM accelerator functions (zkvm_accelerators.h) the guest
// links, on LambdaVM's calls.
//
//   zkvm_keccak256            Keccak-256 call (-5), whole buffer
//   zkvm_sha256               SHA-256 compression call (-1), one per 64-byte block
//   zkvm_secp256k1_ecrecover  ECDSA recovery call (-12); evmone's software recovery
//                             when the call bails (its status 1)
//
// Each call's operands must be 8-aligned (SHA-256, recovery) and must not cross a
// 2^32 boundary of the low address word. Heap and static data lie below
// 0xC000_0000, so operands are staged in static buffers when they do not qualify
// (stack buffers near the top of the address space, unaligned pointers).
//
// The families still without a LambdaVM implementation (MODEXP, BLS12-381, KZG)
// stop the run with a panic when reached: never a made-up result.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>

#include <evmone_precompiles/secp256k1.hpp>

#include "zkvm_accelerators.h"

extern "C" [[noreturn]] void zeg_lambda_panic(const char* msg, size_t len);

namespace {

constexpr uint64_t kTop = uint64_t{1} << 32;

[[noreturn]] void unsupported(const char* what) {
    zeg_lambda_panic(what, std::strlen(what));
}

inline bool below_boundary(uintptr_t addr, uint64_t last) {
    return (addr & (kTop - 1)) + last < kTop;
}

// ---- Keccak-256 ------------------------------------------------------------------
inline void keccak_call(const uint8_t* data, size_t len, uint8_t* out) {
    register uintptr_t a0 asm("a0") = reinterpret_cast<uintptr_t>(data);
    register uintptr_t a1 asm("a1") = len;
    register uintptr_t a2 asm("a2") = reinterpret_cast<uintptr_t>(out);
    register intptr_t a7 asm("a7") = -5;
    asm volatile("ecall" : : "r"(a0), "r"(a1), "r"(a2), "r"(a7) : "memory");
}

// The executor's condition: every 136-byte block window of the input and the
// 32-byte digest below one 2^32 boundary.
inline bool keccak_fits(uintptr_t data, uint64_t len, uintptr_t out) {
    return len < kTop && (data & (kTop - 1)) + len + 136 <= kTop && (out & (kTop - 1)) + 32 <= kTop;
}

// ---- SHA-256 ---------------------------------------------------------------------
alignas(8) uint8_t g_sha_state[32];
alignas(8) uint8_t g_sha_block[64];

constexpr uint8_t kSha256Iv[32] = {
    0x6a, 0x09, 0xe6, 0x67, 0xbb, 0x67, 0xae, 0x85, 0x3c, 0x6e, 0xf3, 0x72, 0xa5, 0x4f, 0xf5, 0x3a,
    0x51, 0x0e, 0x52, 0x7f, 0x9b, 0x05, 0x68, 0x8c, 0x1f, 0x83, 0xd9, 0xab, 0x5b, 0xe0, 0xcd, 0x19,
};

inline void sha256_compress(const uint8_t* block) {
    register uintptr_t a0 asm("a0") = reinterpret_cast<uintptr_t>(g_sha_state);
    register uintptr_t a1 asm("a1") = reinterpret_cast<uintptr_t>(block);
    register intptr_t a7 asm("a7") = -1;
    asm volatile("ecall" : : "r"(a0), "r"(a1), "r"(a7) : "memory");
}

// ---- secp256k1 recovery ------------------------------------------------------------
alignas(8) uint8_t g_ecrec_out[72];  // Q.x || Q.y (big-endian) || status (u64 LE)
alignas(8) uint8_t g_ecrec_sig[64];  // r || s
alignas(8) uint8_t g_ecrec_msg[32];

// The group order n, big-endian.
constexpr uint8_t kSecpN[32] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe,
    0xba, 0xae, 0xdc, 0xe6, 0xaf, 0x48, 0xa0, 0x3b, 0xbf, 0xd2, 0x5e, 0x8c, 0xd0, 0x36, 0x41, 0x41,
};

// 1 <= x < n for a 32-byte big-endian x.
inline bool in_scalar_range(const uint8_t* x) {
    bool nonzero = false;
    for (int i = 0; i < 32; ++i) nonzero |= x[i] != 0;
    if (!nonzero) return false;
    for (int i = 0; i < 32; ++i) {
        if (x[i] != kSecpN[i]) return x[i] < kSecpN[i];
    }
    return false;
}

inline void ecrec_call(uint64_t parity) {
    register uintptr_t a0 asm("a0") = reinterpret_cast<uintptr_t>(g_ecrec_out);
    register uintptr_t a1 asm("a1") = reinterpret_cast<uintptr_t>(g_ecrec_sig);
    register uintptr_t a2 asm("a2") = reinterpret_cast<uintptr_t>(g_ecrec_msg);
    register uint64_t a3 asm("a3") = parity;
    register intptr_t a7 asm("a7") = -12;
    asm volatile("ecall" : : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a7) : "memory");
}

}  // namespace

extern "C" {

zkvm_status zkvm_keccak256(const uint8_t* data, size_t len, zkvm_keccak256_hash* output) {
    uint8_t* out = output->data;
    if (keccak_fits(reinterpret_cast<uintptr_t>(data), len, reinterpret_cast<uintptr_t>(out))) {
        keccak_call(data, len, out);
        return ZKVM_EOK;
    }
    // Stage the operands on the heap (below 2^32 - 136 by construction).
    uint8_t* copy = static_cast<uint8_t*>(std::malloc(len + 32));
    std::memcpy(copy, data, len);
    keccak_call(copy, len, copy + len);
    std::memcpy(out, copy + len, 32);
    return ZKVM_EOK;
}

zkvm_status zkvm_sha256(const uint8_t* data, size_t len, zkvm_sha256_hash* output) {
    std::memcpy(g_sha_state, kSha256Iv, 32);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        const uint8_t* block = data + i;
        const uintptr_t at = reinterpret_cast<uintptr_t>(block);
        if ((at & 7) != 0 || !below_boundary(at, 63)) {
            std::memcpy(g_sha_block, block, 64);
            block = g_sha_block;
        }
        sha256_compress(block);
    }
    const size_t rest = len - i;
    std::memset(g_sha_block, 0, 64);
    std::memcpy(g_sha_block, data + i, rest);
    g_sha_block[rest] = 0x80;
    if (rest >= 56) {
        sha256_compress(g_sha_block);
        std::memset(g_sha_block, 0, 64);
    }
    const uint64_t bits = static_cast<uint64_t>(len) * 8;
    for (int k = 0; k < 8; ++k) g_sha_block[63 - k] = static_cast<uint8_t>(bits >> (8 * k));
    sha256_compress(g_sha_block);
    std::memcpy(output->data, g_sha_state, 32);
    return ZKVM_EOK;
}

zkvm_status zkvm_secp256k1_ecrecover(const zkvm_secp256k1_hash* msg,
                                     const zkvm_secp256k1_signature* sig, uint8_t recid,
                                     zkvm_secp256k1_pubkey* output) {
    if (recid > 1 || !in_scalar_range(sig->data) || !in_scalar_range(sig->data + 32))
        return ZKVM_EFAIL;
    std::memcpy(g_ecrec_sig, sig->data, 64);
    std::memcpy(g_ecrec_msg, msg->data, 32);
    uint64_t status = 1;  // a call that writes nothing reads as a bail
    std::memcpy(g_ecrec_out + 64, &status, 8);
    ecrec_call(recid);
    std::memcpy(&status, g_ecrec_out + 64, 8);
    if (status == 0) {
        std::memcpy(output->data, g_ecrec_out, 64);
        return ZKVM_EOK;
    }
    if (status == 2) return ZKVM_EFAIL;  // proven: no key
    // A bail proves nothing: recover in software.
    namespace secp = evmone::crypto::secp256k1;
    const auto pt = secp::secp256k1_ecdsa_recover(
        std::span<const uint8_t, 32>{msg->data, 32}, std::span<const uint8_t, 32>{sig->data, 32},
        std::span<const uint8_t, 32>{sig->data + 32, 32}, recid != 0, secp::RecoveryMode::malleable);
    if (!pt.has_value()) return ZKVM_EFAIL;
    pt->to_bytes(std::span<uint8_t, 64>{output->data, 64});
    return ZKVM_EOK;
}

// ---- not yet on LambdaVM calls: stop the run if reached ----------------------------
zkvm_status zkvm_modexp(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t,
                        uint8_t*) {
    unsupported("guest: MODEXP is not implemented on LambdaVM yet");
}
zkvm_status zkvm_kzg_point_eval(const zkvm_kzg_commitment*, const zkvm_kzg_field_element*,
                                const zkvm_kzg_field_element*, const zkvm_kzg_proof*, bool*) {
    unsupported("guest: KZG point evaluation is not implemented on LambdaVM yet");
}
zkvm_status zkvm_bls12_g1_add(const zkvm_bls12_381_g1_point*, const zkvm_bls12_381_g1_point*,
                              zkvm_bls12_381_g1_point*) {
    unsupported("guest: BLS12-381 is not implemented on LambdaVM yet");
}
zkvm_status zkvm_bls12_g1_msm(const zkvm_bls12_381_g1_msm_pair*, size_t, zkvm_bls12_381_g1_point*) {
    unsupported("guest: BLS12-381 is not implemented on LambdaVM yet");
}
zkvm_status zkvm_bls12_g2_add(const zkvm_bls12_381_g2_point*, const zkvm_bls12_381_g2_point*,
                              zkvm_bls12_381_g2_point*) {
    unsupported("guest: BLS12-381 is not implemented on LambdaVM yet");
}
zkvm_status zkvm_bls12_g2_msm(const zkvm_bls12_381_g2_msm_pair*, size_t, zkvm_bls12_381_g2_point*) {
    unsupported("guest: BLS12-381 is not implemented on LambdaVM yet");
}
zkvm_status zkvm_bls12_pairing(const zkvm_bls12_381_pairing_pair*, size_t, bool*) {
    unsupported("guest: BLS12-381 is not implemented on LambdaVM yet");
}
zkvm_status zkvm_bls12_map_fp_to_g1(const zkvm_bls12_381_fp*, zkvm_bls12_381_g1_point*) {
    unsupported("guest: BLS12-381 is not implemented on LambdaVM yet");
}
zkvm_status zkvm_bls12_map_fp2_to_g2(const zkvm_bls12_381_fp2*, zkvm_bls12_381_g2_point*) {
    unsupported("guest: BLS12-381 is not implemented on LambdaVM yet");
}

}  // extern "C"
