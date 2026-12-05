# Lambda VM Prover

STARK prover for the Lambda VM. Proves correct execution of RISC-V ELF binaries by generating a multi-table STARK proof (CPU, decode, bitwise, branch, LT, shift, MUL, DVRM, MEMW, LOAD, page, register, halt, copy, keccak, and the precompile tables) and provides the matching native verifier.

Published as `lambda-vm-prover`. Consumed by [`bin/cli`](../bin/cli) and by the benchmarks; you can also use it directly from Rust.

## Usage

```rust
use lambda_vm_prover as prover;
use prover::lfm::last_level::ProofCompression;
use prover::lfm::levels::prove_blake3_block_compression;
use prover::lfm::levels_file::BlockLevelsFile;

let elf = std::fs::read("ethrex.elf").unwrap();
let input = std::fs::read("block.bin").unwrap();
let level = ProofCompression::DEFAULT;
let run = prove_blake3_block_compression(&elf, &input, level, false).unwrap();
let bytes = BlockLevelsFile::of_compression(&run, level)
    .unwrap()
    .to_published_bytes(level)
    .unwrap();

let (level, file) = BlockLevelsFile::from_published(&bytes, Some(level)).unwrap();
let output = file.verify_compression_ethrex(&elf, level, None).unwrap();
```

## Public API

One entry per proof kind; everything else is crate-private.

| Item | Description |
|---|---|
| `lfm::levels::prove_blake3_block_compression(elf, input, level, stream_wrap)` | Prove a block: the BLAKE3 WHIR base proof and its recursion levels, in the CLI's format. |
| `lfm::levels_file::BlockLevelsFile` | The proof file: `of_compression`, `to_published_bytes`, `from_published`, `from_range_published`. |
| `BlockLevelsFile::verify_compression(elf, level)` | Verify the proof against a trusted ELF, for any guest. It checks no chain configuration. |
| `BlockLevelsFile::verify_compression_ethrex` / `verify_range_compression_ethrex` / `verify_ethrex` | Check that the output is an ethrex block's under the expected chain configuration, then verify the proof against a trusted ELF. |
| `lfm::levels::verify_block_levels_file`, `lfm::cluster_levels::verify_cluster_block_levels_file` (and their `_with_chain_config` forms) | The proof-only verifiers of a last-level file and of a range file; the `_with_chain_config` forms add the ethrex chain-configuration check. |
| `cluster_runner::{prove, verify}` | Prove and verify across machines. |
| `block_whir::{prove_block_whir_observed_groups, prove_block_whir_local_observed_groups, verify_block_whir}` | The base proof alone. |
| `count_elements(elf, private)` | Build traces and return `(main, aux)` field-element counts without running the proof step. |

## Features

| Feature | Description |
|---|---|
| `parallel` (default) | Rayon parallelism across tables and FFTs. |
| `cuda` | GPU proving; needs an NVIDIA GPU and `nvcc` (see the root README's GPU tests). |
| `diagnostics` | The diagnostic environment words: host-path switches and card-versus-host cross-checks. A shipped binary never has it. |
| `debug-checks` | Runs `validate_trace` and prints a per-bus LogUp balance report after proving. Forwarded to `crypto/stark`. |
| `instruments` | Per-phase timing and heap-usage report (execute, trace build, AIR construction, prove). |

To run the test suite with debug output:

```sh
cargo test --release -p lambda-vm-prover --features debug-checks -- --nocapture
```

See the root [`README.md`](../README.md) for the end-to-end workflow (compiling guest programs, the CLI wrapper, benchmarks).
