# Lambda VM CLI

A command-line interface for executing, proving, and verifying RISC-V ELF programs using the Lambda VM zkVM.

## Installation

```sh
cargo build --release -p cli
```

The binary will be available at `target/release/cli`.

## Producing an ELF

The CLI consumes RISC-V ELF binaries. The repo ships ready-to-use guest programs that you can compile with:

```sh
# RISC-V assembly tests → executor/program_artifacts/asm/*.elf
make compile-programs-asm

# Rust guest programs → executor/program_artifacts/rust/*.elf  (needs the sysroot + nightly toolchain)
make compile-programs-rust

# Benchmark programs → executor/program_artifacts/bench/*.elf  (needs the sysroot + nightly toolchain)
make compile-bench
```

See the root [`README.md`](../../README.md) for the toolchain setup.

## Commands

### Execute

Run a RISC-V ELF program without generating a proof. Useful for testing and debugging.

```sh
cargo run -p cli --release -- execute <PROGRAM.elf> [--private-input <FILE>] [--flamegraph <FILE>] [--flamegraph-raw] [--flamegraph-checkpoint-cycles <N>] [--cycle-budget <N>] [--cycles]
```

| Flag | Description |
|---|---|
| `--private-input <FILE>` | Pass private input bytes to the guest (read via `get_private_input()`). |
| `--flamegraph <FILE>` | Generate folded-stack flamegraph output. See [Guest Program Flamegraphs](#guest-program-flamegraphs). |
| `--flamegraph-raw` | Key the folded stacks by raw hex address instead of resolving them through the ELF symbol table (pairs with `scripts/enrich_flamegraph.py`). Needs `--flamegraph`. |
| `--flamegraph-checkpoint-cycles <N>` | Write the folded output to `--flamegraph` every N cycles, so a killed run still leaves partial output. Needs `--flamegraph`. |
| `--cycle-budget <N>` | Stop execution early once at least N cycles have run. |
| `--cycles` | Count instructions during execution and print the dynamic instruction count. Also reports `Keccak calls` / `Ecrec calls` / `Dma calls` (accelerator syscall invocations), plus `Dma bytes` copied and the `Dma rows` those copies add to the trace before its power-of-two padding. One guest `memcpy` is chunked into several DMA ecalls, so the byte and row lines, not the call count, are what the copies cost. The lines cover `memcpy`, `memmove` and `memset`, which share one ecall path and one table; the commit byte loop lives in that same table but is not tallied here. Combined with `--flamegraph`, the accelerator lines are omitted (the flamegraph path exposes no per-log data). |

### Estimate proving cost

Use a release build of the CLI. Estimation runs the guest and counts rows for the default single-card `prove` pipeline. It works with the CPU-only CLI and creates no proof.

```sh
cli estimate before.elf --input block.bin
cli estimate before.elf --input block.bin --compare after.elf --input2 block.bin
```

The estimator reports dimensionless cost points, scaled so mainnet block
25475471 scores 1,000 points with the benchmark guest and input. Use point
differences and ratios to compare two executions or two versions of a guest.
Lower scores indicate cheaper executions to prove. In comparison mode, a
total B/A ratio of `0.900x` means the model scores the second run 10% cheaper.
The phase and syscall comparisons show where the cost changed. Wall-clock
predictions on any machine are outside the scope of the score.

The score adds five phase contributions. Execute uses guest cycles and
grouped host syscall work. Build uses rows written and field operand words.
Phase A uses padded main cells. Phase B uses padded lookup slots. Levels use
a fixed term and the base opening width as a proxy for the first level's size.

Precompile contributions are shown by guest syscall. Higher-level
operations such as BN254 pairing and KZG evaluation use these field and
arithmetic syscalls, and their work is included in the corresponding rows.
The precompile table shows direct trace families and host work. Ordinary
guest instructions and accesses to shared tables remain part of the phase
totals.

The table view shows real rows, padded rows, rows of headroom before the
height grows, the AIR widths and lookup counts, and the commitment group.
A dash means the table is fixed-size or at its chunk cap. A full cut may still have empty rows, and
filling those rows can avoid adding another table. Deduplication happens
before padding, so a change in operands can affect rows even when cycles stay
the same. The Aux column is the AIR's legacy LogUp width. The default WHIR
pipeline instead argues lookups with GKR.

The instruction equivalents compare marginal trace work before padding
and grouping. They price an extra operation's trace rows in plain RISC-V
CPU rows. The precompile contributions and total additionally account for
the operation's host work. The estimator counts the actual ECRECOVER helper
rows for each execution. The score can move in steps at padding or grouping
boundaries.

### Prove

Prove a RISC-V program with a BLAKE3 WHIR base and BLAKE3 recursion levels.
The first level verifies the base and each level above verifies the one below.
The output file contains the block statement, the last level's proof, and the
points at which the verifier evaluates each digested level's instruction columns.
The file version is the profile's (`block_file_version`): in the default design B build
56 at compression 4 and 57 at compression 3 (design W) for one card, 0xb8 for two cards
with 0xb9 on W's last level. Older versions are refused by name.
For GPU proving, build with `cargo build --release -p cli --features cuda`.

**Design B is the cli's default build** (`designb-v3`). Its prove and verify read the release
files of the Ethereum guest (`LAMBDA_DESIGNB_*`, listed in the release folder's README and in the
top-level [README](../../README.md#release-files)); a prove without them is refused by name, and a
verify needs a verifier key that pins them. Another program needs no release file: `cli program-key`
makes its package from its ELF (see [Program packages](#program-packages)). To run the commands below
with no release file, build the general format: `cargo build --release -p cli --no-default-features`.

The format is fixed. The 7-round BLAKE3 base runs at blowup 2 with the WHIR round form and
checks RAM by aligned 8-byte words. Both commands refuse environment overrides for the
proof format. Each compression level has fixed recursion parameters.

**128-bit security target.** Design B's release formats (one card at compression 4, two-card
design W at compression 3): each WHIR opening chain targets 128 bits; summed over all opening
chains and all other soundness terms of a whole proof, using proven bounds only (Johnson radius,
DKT26 Theorem 4.4), the 324 proofs we counted give a median of 124.8 bits on one card and 124.5 on
two cards, and the lowest gives 123.6 (under BCHKS25 Theorem 4.6 as printed: 118.1, 118.0 and
116.8); the collision resistance of BLAKE3 is assumed and not part of the sum.

The general format (`--no-default-features`): the weakest round is 129.06 bits under [BCHKS25 Theorem 4.6](https://www.math.toronto.edu/swastik/rs-proximity-gaps-2025.pdf#page=28)
(mutual correlated agreement up to the Johnson radius), whose bound is proven in [DKT26 Theorem 5.12](https://eprint.iacr.org/2026/2056)
and machine-checked in [ArkLib](https://github.com/Verified-zkEVM/ArkLib). Summing all errors in the default published block proof gives
about 123 bits (general format, not recounted for this release). BLAKE3's 256-bit output caps the claim at 128 bits.

Run `verify` on the proof file.

```sh
cli prove <PROGRAM.elf> --input <INPUT.bin> -o block.proof [--compression 1|2|3|4] [--time] [--digest]
```

| Flag | Description |
|---|---|
| `--input <FILE>` | The block's private input (the guest reads it with `get_private_input()`). |
| `-o, --output <FILE>` | Output path for the block proof. Required. |
| `--time` | Print the proving time from the levels driver's clock, from its start (after the allocator's purge and the card's settle) to the last level's end. It includes the process's first lock of the pinned-memory pool, which the base takes at its entry (seconds at a 32 GiB pool; the `BLOCK PINNED POOL LOCKED` line on stderr gives them), and leaves out reading the files and writing the proof, so it is not the process's wall time. |
| `--digest` | Print the BLAKE3 digest of the last level's file. |
| `--compression <1\|2\|3\|4>` | Select a fixed compression level. The flag overrides `LAMBDA_VM_COMPRESSION`. |
| `--pipeline levels` | Explicit spelling for the default. |

Compression level 1 is the default. It uses two recursion levels and the file grows with the block.
Levels 2–4 stop when the final recursion program fits one group of at most two
stacked polynomials. Usually this takes three recursion levels. Larger inputs
can add an ordinary level. The wrap uses blowup 4, 8 or 16 (levels 2, 3 and 4
respectively) and produces near-constant file sizes. The help reports sizes
in decimal KB: for levels 1 and 2, mainnet blocks 25475471 (median) and 25481021 (large),
with added time relative to compression level 1; for levels 3 and 4, the range measured over
the 151 mainnet blocks of the design B release (design W on two cards, and one card).

The levels files use a flat statement and a tight proof encoding (the versions above).
The verifier reads the compression level from the file header. The
environment only selects a level when proving.

stdout carries the public output and the requested numbers; the run's progress lines go to stderr.

The word memory format supports halt, `memcpy`, `memmove`, `memset`, commit, `keccak256`,
ECREC, SHA-256 compression, MULMOD, MODEXP, the BLS12-381 and BN254 base and
extension field calls, the bn254 G1 scalar multiplication and the JUMPDEST analysis of an
EVM code. The executor refuses any
other syscall number as unknown.

The block commands and the cluster runner install the production settings in
`prover/src/setup.rs` as the library's defaults for any unset posture knobs; nothing is
written to the environment. These include table parallelism, WHIR retention, the Merkle
tree cache cap, execution scheduling, and the grind search. The `BLOCK POSTURE` lines
on stderr show the resulting settings. The binary uses jemalloc's never-purge posture.

#### Proving across machines

Run `cli worker TOPOLOGY ID` on each worker and `cli prove PROGRAM.elf --topology TOPOLOGY`
on the coordinator with the usual input and output options. To reuse local files,
run the worker with `--input-dir DIR` and name each file with its lowercase BLAKE3
digest in hex. Use a directory you control. The authenticated coordinator supplies
lengths and digests and learns which files match. The coordinator streams each
file the worker needs, and the worker checks its length and digest before proving.
Use the same executable build on every machine and run on a private network or
tunnel to keep inputs confidential.

#### Running on a smaller machine

`prove` sizes its host memory to a target: by default the smaller of the cgroup's memory limit and the
machine's `MemTotal`, less 10 GiB. Every table stays in memory until it is opened, so the target does not lower what a
block takes: a block whose forecast passes it is refused by name, with the forecast, the target and the host's memory,
and a series goes on with the next block. The forecast grows with the guest's cycles and with every kind of table its
execution fills, each at a cost taken from measured proves. Its cycles are checked while the block executes, its tables when the execution has ended and
before the last of them are built. Later still, if the card has no room for part of a proof, that part is built in host
memory, tens of GiB at a time; it is refused first when it would pass the target, which can be tens of seconds into the
block. To leave room for other processes, set the target yourself:

```sh
LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB=24 cli prove <PROGRAM.elf> --input <INPUT.bin> -o block.proof
```

The value is in GiB (fractions allowed); the proof's bytes do not depend on it. The `BLOCK MEMORY PLAN` line on stderr
gives the forecast and the target. These checks run for one card with the production options; elsewhere a
`BLOCK MEMORY WARNING` line says that a block is past the target, and the block goes on. Dropping tables and rebuilding
them for the openings (live regeneration, `LAMBDA_VM_BLOCK_REGEN`) is off in this version. The old name
`LAMBDA_VM_BLOCK_SPILL_TARGET_GIB` is refused.

### Verify

```sh
cli verify <block.proof> <guest.elf> [--chain-config-hash <HEX>] [--compression 1|2|3|4] [--verifier-key <KEY>] [--memory-mode auto|low|one-pass] [--time]
```

In the default design B build the verify also needs the release words (`LAMBDA_DESIGNB_KEY`,
`LAMBDA_DESIGNB_MACROS`, `LAMBDA_DESIGNB_TIERS`, `LAMBDA_DESIGNB_RANGE_TIERS`, `LAMBDA_DESIGNB_KC_BUNDLE`
and, for design W, `LAMBDA_DESIGNB_W_LIST`) and `--verifier-key` with a key that pins those files;
without them it is refused. The commands for one card (compression 4) and for design W (compression
3) are in the top-level [README](../../README.md#release-files) and in the release folder's README.
A pinning key is made by `lean_plan kcpin` from a key without a bundle; `cli verifier-key` makes a
key of the general format, which pins no release file. A `--no-default-features` build verifies the
general format and takes `--verifier-key` as an option; it refuses, by name, a key that pins design B
release files.

`cli import-release` turns the release files and their key into a program package, which
`cli verify-program` takes with no release word.

The ELF is the trusted ethrex guest built from this tree:
`executor/program_artifacts/rust/ethrex_gp2.elf` (ethrex's guest-program-v2, the
default), or the legacy `executor/program_artifacts/rust/ethrex.elf`. Both commit
the same public output, 192 bytes:
ethrex's five 32-byte fields (initial state root, final state root, last block
hash, chain ID, transaction count) and the Keccak-256 of the chain
configuration the block was executed under. Any other output, such as the
160-byte output of an older guest, is refused by name. Before the proof is
checked, the configuration hash is checked: a block of mainnet, Sepolia or
Hoodi is accepted only under that network's own configuration hash (fixed in
`executor/src/ethrex_output.rs`), and a block of any other chain ID only with
`--chain-config-hash <HEX>`, the hash you trust for that chain. Compute it from
the chain's genesis file, never from a proof:

```sh
cd tooling/ethrex-tests && cargo run --release --example chain_config_hash -- <genesis.json>
```

The verifier prints `Chain configuration hash: 0x…` and then `Output: …`.

The verifier derives the recursion programs from the trusted ELF, the claimed
block statement and, in the design B build, the release files the verifier key pins (level 1
from the release ROM of bodies, the levels above as closing levels from the pinned tier files).
It evaluates the instruction columns of each ordinary level
at the group's point and compares the resulting digest with the one the final
proof publishes. It then verifies the final proof and checks the statement's
claim. An optional `--compression` requires the file to declare that level.

ROM (read-only memory, by analogy): a pre-made table of level-1 code pieces (bodies), looked up by id,
pinned by the program key and only ever read. This is not the guest program's ROM in the sense other zkVMs
use the word (the table of the guest's own instructions); it holds pieces of the recursion's level-1
program.

The same verifier accepts tight range archives from `prove --topology`, which
uses the same compression flag, environment word and default. The range archive
carries its canonical leaf map and each leaf's grouped evaluation points.
Unknown levels and older formats are refused before decoding the proof.
`--time` prints one `VERIFY STEP:` line per step. The command exits 0 on success
and 1 on failure.

The derivation runs before the proof is checked and its work grows with the block the statement states, so a
large block takes tens of seconds to verify on a many-core host. `--time` prints the verification alone, after the
file and the ELF are read.

### Program packages

A package is all that the prover and the verifier of one program read: a directory with the program's
key, its ELF and a few files. The top-level [README](../../README.md#release-files) says what to trust
in one and which digest to compare.

```bash
cli vm-key -o <VM.key> [--prover-stamp <HEX>]          # the VM's key: names no program
cli build-stamp                                        # a build's stamp, for --prover-stamp
cli program-key <VM.key> <guest.elf> --digest|--output-len 0|32|192|--ethrex -o <PACKAGE>
                [--input <FILE>]... [--tiers <FILE>] [--compression 1|2|3|4]
                [--rom <FILE> --macros <FILE>]         # shared by programs; --tiers and --input may go with them
cli check-package <PACKAGE> [--input <FILE>]...        # derive its roots, own bodies and a tier file given; the VM's own is compared
                [--derive-tiers]                       # and the entries of the VM's own tier file
                [--rom <FILE> --macros <FILE>]         # your copies of the shared files it was made with
cli plan-check <PACKAGE> --input <FILE>...             # would a proof of these be refused? nothing is proved
                [--verifier <CLI>] [--chain-config-hash <HEX>] [--full] [--counted] [--files <DIR>]
cli import-release <VM.key> <guest.elf> --verifier-key <KEY> --compression 1|2|3|4 -o <PACKAGE>
                [--prover-key <KEY> --prover-bundle <FILE>]
cli prove-program <PACKAGE> [--input <FILE>] -o <PROOF> [--output-file <FILE>] [--time]
cli verify-program <PACKAGE> <PROOF>... [--output-file <FILE>]... [--digest-only]
                [--chain-config-hash <HEX>] [--memory-mode auto|low|one-pass] [--time]
```

`--memory-mode` chooses memory against time for a heavy statement; the verdict is the same. `auto` takes one pass
up to 10 M leaves of level 1 (the largest of 224 mainnet blocks has 6.67 M) and derives a larger statement in
batches, twice; also one of 334 groups or 6,667 tables, whatever its leaves. The two programs of a two-card
proof share these limits. `low` does so from 1 M leaves on: it is for a few threads, as with many
their own buffers count for more. `one-pass` never does.

Nobody opens part of a package: it is made beside its place and renamed (after a power loss, make it
again). It is never written over another one or over a file (an empty directory that another process
makes at its place in the last moment is replaced).

`prove-program` takes new files only. Before proving it refuses a proof or an output that exists, a path
that does not end in a file name, a name in `.tmp` or `.link` (its temporary files have such names) and
a file system without hard links. It writes the two once the proof states that output. With one writer
both are there afterwards or neither is, with two exceptions, which the error names: a file that could
not be removed again after a failure, and both files in place in a directory that could not be synced.
They are two files, not one atomic step: a reader that looks between them can meet one alone, and a
crash can leave one alone or temporary files. Two names that differ by letter case alone, on a volume
that ignores it, are refused only after the prove.

`import-release` copies the release's files and refuses a release that can't do what the package claims:
no one-card tier file, another compression, a file cut short, or two bundles not made from the same
recordings. How those files are made: [Making a tuned release](../../docs/tuned_release.md).

### Prove across machines

```sh
cli worker <TOPOLOGY> <ID> [--runs N]          # on each worker
cli prove <PROGRAM.elf> --topology <TOPOLOGY> [--input <INPUT.bin>] --output <FILE>
    [--runs N] [--compression 1|2|3|4]         # on the coordinator
cli verify <FILE> <PROGRAM.elf> --statement <STATEMENT|->
```

The coordinator splits the block over the topology's TCP workers, publishes
each run's file at `<FILE>`, then checks it. A refused file is recorded in
`<FILE>.refused` and replaced with a checked local proof. `verify --statement`
checks such a file against an archived statement (`-`: the one published with
it). It checks the proof only, for any guest, and prints `CLUSTER VERIFY
ACCEPTED` with the chain configuration the output states; it applies no chain
configuration policy.

### Prove a WHIR base

```sh
cli prove-base <PROGRAM.elf> [--input <INPUT.bin>] [--output <FILE>] [--base b3]
```

Proves the WHIR base `prove` proves under its levels, in the same format, and
verifies it on the host. An optional output contains the base proof archive.

## Examples

```sh
# Compile the bundled assembly tests
make compile-programs-asm

# Execute a simple program
cargo run -p cli --release -- execute executor/program_artifacts/asm/add.elf

# Prove a mainnet block with the ethrex_gp2 guest and report the proving time
make compile-programs-rust ethrex-gp2-real-block-input
cargo run -p cli --release -- prove executor/program_artifacts/rust/ethrex_gp2.elf \
    --input executor/tests/ethrex_gp2_mainnet_25368371.bin -o /tmp/block.proof --time

# Verify it. Mainnet's configuration hash is built in.
cargo run -p cli --release -- verify /tmp/block.proof executor/program_artifacts/rust/ethrex_gp2.elf
```

The legacy guest (`ethrex.elf`, rkyv input such as `executor/tests/ethrex_empty_block.bin`)
proves and verifies the same way; that fixture's block is on a test chain, so its
verify needs `--chain-config-hash <HEX>` (see Verify).

The former `prove-block`, `verify-block`, and `prove-block-base` spellings
are deprecated aliases.

The `prove` and `verify` commands refuse the retired `--blowup`, `--cells`,
`--cycles`, `--elements`, `--whir`, `--continuations`, and `--epoch-size-log2`
flags. Use `execute --cycles` for cycle counts.

## Guest Program Flamegraphs

Generate flamegraphs showing where the guest RISC-V program spends its execution time (by instruction count).

### Generate Folded Stacks

```sh
cargo run -p cli --release -- execute <PROGRAM.elf> --flamegraph folded.txt
```

### Convert to SVG

Requires [inferno](https://github.com/jonhoo/inferno) or [flamegraph.pl](https://github.com/brendangregg/FlameGraph):

```sh
# Install inferno (one-time)
cargo install inferno

# Generate SVG
cat folded.txt | inferno-flamegraph > flamegraph.svg
```

### Example

```sh
# Generate flamegraph for quicksort benchmark
cargo run -p cli --release -- execute executor/program_artifacts/bench/quicksort.elf --flamegraph /tmp/quicksort.txt
cat /tmp/quicksort.txt | inferno-flamegraph --title "quicksort" > quicksort_flamegraph.svg
```

### Notes

- The flamegraph shows **instruction count** per function, not wall-clock time
- Function names are demangled from Rust symbols
- Inlined functions won't appear (they're merged into their caller)
- Syscalls using `ecall` are not tracked as separate function calls
