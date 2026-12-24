// main.cpp: LambdaVM entry of the C++ block guest (replaces ziskethone's src/main.cpp).
//
// Reads one ZEG0 container (ziskethone's block input) from the private input,
// validates and executes the block with zeg::run, and commits LambdaVM's 192-byte
// ethrex statement (executor/src/ethrex_output.rs), each field 32 bytes, integers
// big-endian:
//   parent state root | final state root | block hash | chain id | tx count |
//   chain configuration hash
//
// Scope, as the ethrex_gp2 guest: one mainnet block under the BPO2 rules. The
// rules are fixed by this ELF (ziskethone's compile-time mainnet schedule), never
// by the input; the block's timestamp must fall in mainnet's BPO2 era, and the
// configuration hash committed is mainnet's. Any input that does not validate
// stops the guest before the commit (zeg::fatal is the panic call).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "zeg/config.hpp"
#include "zeg/fatal.hpp"
#include "zeg/run.hpp"
#include "zkvm_io.h"

namespace {

// `lambda-vm/ethrex/chain-config/v1` hash of mainnet's configuration
// (KNOWN_CHAINS in executor/src/ethrex_output.rs).
constexpr uint8_t kMainnetConfigHash[32] = {
    0xde, 0x80, 0x54, 0xa5, 0xfc, 0xe1, 0xe2, 0x45, 0x0d, 0xb9, 0x59, 0x1c, 0xf7, 0xe5, 0x4c, 0x07,
    0xa7, 0x72, 0x00, 0x84, 0x9e, 0x01, 0x4b, 0xc2, 0x11, 0xd6, 0x7d, 0xef, 0x16, 0xf2, 0x65, 0x86,
};
// Mainnet's bpo2Time; the pinned genesis schedules no later fork.
constexpr uint64_t kMainnetBpo2Time = 1767747671;
constexpr uint64_t kMainnetChainId = 1;
static_assert(zeg::kChainId == kMainnetChainId, "the LambdaVM build is mainnet's");

void put_be64(uint8_t* word32, uint64_t v) {
    for (int i = 0; i < 8; ++i) word32[31 - i] = static_cast<uint8_t>(v >> (8 * i));
}

}  // namespace

int main() {
    // The input region starts at 0xFF00_0004 (4 mod 8); ziskethone's readers need the
    // container 8-aligned, so copy it once onto the heap.
    const uint8_t* src = nullptr;
    size_t len = 0;
    read_input(&src, &len);
    if (len < 8) zeg::fatal("input too small for the ZEG0 magic");
    auto* buf = static_cast<uint8_t*>(std::malloc(len));  // 16-aligned
    std::memcpy(buf, src, len);

    uint8_t unused_out[32];
    zeg::RunStatement st{};
    if (zeg::run(buf, len, unused_out, nullptr, &st) != 0) {
        zeg::fatal("run stopped before the block hash");
    }
    if (st.timestamp < kMainnetBpo2Time) zeg::fatal("block predates mainnet's BPO2 rules");

    uint8_t out[192] = {};
    std::memcpy(out, st.parent_state_root, 32);
    std::memcpy(out + 32, st.state_root, 32);
    std::memcpy(out + 64, st.block_hash, 32);
    put_be64(out + 96, kMainnetChainId);
    put_be64(out + 128, st.tx_count);
    std::memcpy(out + 160, kMainnetConfigHash, 32);
    write_output(out, sizeof out);
    return 0;
}
