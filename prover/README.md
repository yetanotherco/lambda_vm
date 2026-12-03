# Lambda VM Prover

STARK prover for the Lambda VM. Proves correct execution of RISC-V ELF binaries by generating a multi-table STARK proof (CPU, decode, bitwise, branch, LT, shift, MUL, DVRM, MEMW, LOAD, page, register, halt, commit, keccak) and provides the matching native verifier.

Published as `lambda-vm-prover`. Consumed by [`bin/cli`](../bin/cli) and by the benchmarks; you can also use it directly from Rust.

## Usage

```rust
use lambda_vm_prover as prover;
use prover::lfm::levels::prove_blake3_block_levels;
use prover::lfm::levels_file::BlockLevelsFile;

let elf = std::fs::read("program.elf").unwrap();
let input = std::fs::read("input.bin").unwrap(); // or an empty slice
let run = prove_blake3_block_levels(&elf, &input).unwrap();
let bytes = BlockLevelsFile::of_run(&run).unwrap().to_bytes().unwrap();

BlockLevelsFile::from_bytes(&bytes).unwrap().verify(&elf).unwrap();
```

## Public API

| Item | Description |
|---|---|
| `lfm::levels::prove_blake3_block_levels(elf, input)` | Prove a run: the BLAKE3 WHIR base proof and its recursion levels, in the CLI's format. |
| `lfm::levels_file::BlockLevelsFile` | The proof file: `of_run`, `to_bytes`, `from_bytes`, and `verify(elf)` against a trusted ELF. |
| `BlockLevelsFile::verify_ethrex(elf, chain_config_hash)` | `verify`, after checking that the output is an ethrex block's and that its chain configuration is the expected one. |
| `count_elements(elf, private)` | Build traces and return `(main, aux)` field-element counts without running the proof step. |

## Features

| Feature | Description |
|---|---|
| `parallel` (default) | Rayon parallelism across tables and FFTs. |
| `debug-checks` | Runs `validate_trace` and prints a per-bus LogUp balance report after proving. Forwarded to `crypto/stark`. |
| `instruments` | Per-phase timing and heap-usage report (execute, trace build, AIR construction, prove). |

To run the test suite with debug output:

```sh
cargo test --release -p lambda-vm-prover --features debug-checks -- --nocapture
```

See the root [`README.md`](../README.md) for the end-to-end workflow (compiling guest programs, the CLI wrapper, benchmarks).
