# ethone: ziskethone's C++ block guest on LambdaVM

The C++ Ethereum block guest of [ziskethone](https://github.com/0xPolygonHermez/ziskethone)
(`cpp-guest/`, by SilentSig Switzerland GmbH, MIT or Apache-2.0: see `LICENSE-MIT` and
`LICENSE-APACHE` here) with the [evmone](https://github.com/ethereum/evmone) interpreter
(Apache-2.0), built as an RV64IM ELF for LambdaVM.

```
make compile-cpp-ethone          # -> executor/program_artifacts/cpp/ethone.elf
cli execute executor/program_artifacts/cpp/ethone.elf --private-input <block>.zeg0 --cycles --print-output
```

Needs clang-18 and ld.lld-18, cmake, git, curl, the Rust guest toolchain
(`nightly-2026-02-01`), a bare-metal `riscv64-unknown-elf-gcc` (its RV64IM libgcc
only) and the LambdaVM sysroot (`make prepare-sysroot`), whose
newlib and GNU libstdc++ headers the guest compiles against. It links no libc or
libstdc++: `platform/runtime.cpp` supplies what the guest uses.

## Sources

`build.sh` fetches, at pinned revisions, into `work/` (git-ignored):

| Source | Revision |
|---|---|
| ziskethone | `d5c2900dfb762c9640093c75007021940a9dbe02`, plus `patches/ziskethone.patch` |
| evmone | `v0.24.0` (`2a4decd05b7e`), plus ziskethone's evmone patches (`cpp-guest/patches/0*-1*.patch`) |
| intx | `v0.15.0` (the version evmone's build pins), sha256-checked, plus `patches/intx.patch` (a byte swap without rev8) |

`patches/ziskethone.patch`, every change to ziskethone's files:

- `zisk/zkvm_u256_le.h`: under `ZEG_LAMBDA`, the U256 ABI from `platform/zkvm_u256_le_lambda.h`.
- `zisk/zkvm_mem.h`, `zisk/zkvm_accelerators.h`, `zisk/zkvm_evm.h`: under `ZEG_LAMBDA`,
  no ZisK CSR markers (the memory functions are libc's, `platform/mem.S`; the JUMPDEST
  bitmap is `platform/accel.cpp`'s).
- `include/zeg/zisk_io.hpp`: under `ZEG_LAMBDA`, debug bytes go to the panic message.
- `include/zeg/run.hpp`, `src/run.cpp`: `run` can report the statement fields
  (parent state root, state root, block hash, transaction count, timestamp).
- `zisk/zkvm_mem.h`: `zkvm_memcmp` of a constant size up to 64 compares doublewords
  inline; `include/zeg/{accounts,contracts,storages,transient_storage,warm_keys}.hpp`:
  their hash-key equality goes through it instead of `std::memcmp` (a library call
  with this clang on RISC-V).

## Platform layer (`platform/`)

- `start.S`: entry, static constructors, `main`, halt with status 0 (any nonzero
  return panics).
- `main.cpp`: replaces ziskethone's `main.cpp`: reads the ZEG0 container (the input
  file is the raw container, without ZisK's u64 length frame), copies it 8-aligned,
  runs the block and commits the 192-byte ethrex statement
  (`executor/src/ethrex_output.rs`). Mainnet, BPO2 rules, as `ethrex_gp2`.
- `runtime.cpp`: allocator (ziskethone's two-ended bump arena), EF I/O, libstdc++ ABI.
- `mem.S`: `memcpy`/`memmove`/`memset` on the copy calls, `memcmp`, as the Rust guests.
- `accel.cpp`: Keccak-256, SHA-256, secp256k1 recovery and the JUMPDEST bitmap on
  LambdaVM calls.
  RIPEMD-160 and BLAKE2F are evmone's software.
- `zkvm_u256_le_lambda.h`: the U256 ABI of ziskethone's evmone patches: the crypto
  library's opcode hooks for DIV, SDIV, MOD, SMOD, ADDMOD and MULMOD, intx otherwise.

## Crypto library (`crypto/`)

A Rust static library on the ethrex guest's provider (`crypto/ethrex-crypto`): MODEXP,
BN254 (G1 add, G1 mul, pairing), the EIP-2537 BLS12-381 operations, KZG point
evaluation and P-256 as the EF `zkvm_*` functions, plus the U256 opcode hooks. It
builds `lambda-vm-syscalls` with `external-runtime`: the C++ runtime keeps the entry,
the memory routines and the heap (Rust allocates through `malloc`).

Build options: ziskethone's evmone backend, JUMPDEST analysis on the JUMPDEST call
(`zkvm_evm_jumpdest_bitmap` in `accel.cpp`), block-hash public output mode (no
EIP-8025 root).
