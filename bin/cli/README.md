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
cargo run -p cli --release -- execute <PROGRAM.elf> [--private-input <FILE>] [--flamegraph <FILE>] [--cycles]
```

| Flag | Description |
|---|---|
| `--private-input <FILE>` | Pass private input bytes to the guest (read via `get_private_input()`). |
| `--flamegraph <FILE>` | Generate folded-stack flamegraph output. See [Guest Program Flamegraphs](#guest-program-flamegraphs). |
| `--cycles` | Count instructions during execution and print the dynamic instruction count. Also reports `Keccak calls` / `Ecsm calls` / `Dma calls` (accelerator syscall invocations), plus `Dma bytes` copied and the `Dma rows` those copies add to the trace before its power-of-two padding. One guest `memcpy` is chunked into several DMA ecalls, so the byte and row lines, not the call count, are what the copies cost. The lines cover `memcpy`, `memmove` and `memset`, which share one ecall path and one table; the commit byte loop lives in that same table but is not tallied here. Combined with `--flamegraph`, the accelerator lines are omitted (the flamegraph path exposes no per-log data). |

### Estimate proving cost

Use a release build of the CLI. Estimation runs the guest and counts rows for the default single-card `prove-block` pipeline. It works with the CPU-only CLI and creates no proof.

```sh
cli estimate before.elf --input block.bin
cli estimate before.elf --input block.bin --compare after.elf --input2 block.bin
```

The score is estimated proving seconds on the reference RTX 5090 and Ryzen 9
9950X. Lower is better. In comparison mode, a total of `0.90x` means the
second run is estimated to cost 10% less. The per-part ratios show where the
work changed. The score models padded main cells and lookup work, with a
fixed term for the final recursion tail. The first recursion level overlaps
the base proof and its work grows with the base shape. Across the 12 recorded
production blocks, leave-one-out estimates had 6.6% mean absolute error,
31.0% maximum error and Spearman rank correlation of 0.986. Small differences
are best checked against a proof timing. The largest miss was a pairing and
KZG-heavy workload with unusually high host execution cost for its trace size.

The table view shows real rows, padded rows, rows of headroom before the
height grows, the AIR widths and lookup counts, and the commitment group.
A dash means the table is fixed-size or at its chunk cap. A full cut may still have empty rows, and
filling those rows can avoid adding another table. Deduplication happens
before padding, so a change in operands can affect rows even when cycles stay
the same. The Aux column is the AIR's legacy LogUp width. The default WHIR
pipeline instead argues lookups with GKR.

The instruction equivalents are marginal estimates before padding, grouping
and fixed tables. Use them to compare, for example, the cost of an additional
SHA-256 compression with extra guest instructions. One compression costs about
160 plain RISC-V instructions. Keccak-256 of 136 aligned bytes costs about
1,950 instructions, including the padding block. A typical successful
ECRECOVER costs about 8,400. Aligned 64-bit and 32-bit loads cost about 1.2 and
1.6 instructions respectively, including their CPU row. The estimator counts
the actual ECRECOVER helper rows for each execution. The score can move in
steps at padding or grouping boundaries, and GPU overlap can differ between
runs.

### Prove

Generate a STARK proof for a RISC-V ELF program execution.

```sh
cargo run -p cli --release -- prove <PROGRAM.elf> -o proof.bin [flags]
```

| Flag | Description |
|---|---|
| `-o, --output <FILE>` | Output path for the serialized proof bundle. Required. |
| `--private-input <FILE>` | Pass private input bytes to the guest. |
| `--blowup <N>` | FRI blowup factor (power of 2). Higher = fewer queries, smaller proof, slower proving. [default: 2] |
| `--time` | Print total proving time. |
| `--cycles` | Run one extra execution outside the timer and print the dynamic instruction count. Also supported with `--continuations`. |
| `--elements` | Build traces and print main-trace and aux-trace field element counts. Monolithic proving only; conflicts with `--continuations`. |
| `--continuations` | Prove as a continuation bundle split into fixed-size epochs. |
| `--epoch-size-log2 <N>` | Continuation epoch size as `2^N` cycles. Requires `--continuations`. Defaults to `20`; values below `18` are rejected. |

### Verify

Verify a proof generated by `prove`.

```sh
cargo run -p cli --release -- verify <PROOF> <PROGRAM.elf> [flags]
```

| Flag | Description |
|---|---|
| `--blowup <N>` | FRI blowup factor used during proving. Must match. [default: 2] |
| `--time` | Print verification time. |
| `--continuations` | Verify a continuation proof bundle produced by `prove --continuations`. |

Returns exit code `0` on successful verification, `1` on failure. `--blowup` must
match the value used during proving.

### Prove a block

Prove a whole block with a BLAKE3 WHIR base and two BLAKE3 recursion levels.
The first level verifies the base and the second verifies the first level.
The output file contains the block statement, the second level's proof, and the
points at which the verifier evaluates the first level's instruction columns (a
version-4 last-level file).
For GPU proving, build with `cargo build --release -p cli --features cuda`.

The default pipeline's format is fixed: the 7-round BLAKE3 base at blowup 2 with the WHIR round form, RAM checked
by aligned 8-byte words, and the levels' own constants. The format flags (`--group`, `--blowup`, `--leaves`,
`--trees`, `--leaf-double-from`, `--leaf-query`, `--argue-pack`, `--memory`, `--page-run`, `--tree-file`) need
`--pipeline tree`, and a format word in the environment (`LAMBDA_VM_ZF_*`, the format's `BLOCK_WHIR_*` words,
`LAMBDA_VM_WHIR_GROUP`, the leaf words, `LAMBDA_VM_B3_BASE_GROUP`, `_ROUNDS`, `_GKR`) is refused by both commands.

Which guests it can prove is below the flags.

`prove-block` does not verify the file it writes; run `verify-block` on it.

```sh
cli prove-block <PROGRAM.elf> --input <BLOCK.bin> -o block.proof [--time] [--digest]
```

| Flag | Description |
|---|---|
| `--input <FILE>` | The block's private input (the guest reads it with `get_private_input()`). |
| `-o, --output <FILE>` | Output path for the block proof. Required. |
| `--time` | Print the proving time: on the default pipeline the levels driver's clock, from its start (after the allocator's purge and the card's settle) to the last level's end. It includes the process's first lock of the pinned-memory pool, which the base takes at its entry (seconds at a 32 GiB pool; the `BLOCK PINNED POOL LOCKED` line on stderr gives them), and leaves out reading the files and writing the proof, so it is not the process's wall time. |
| `--digest` | Print the BLAKE3 digest of the final proof's bytes (on the default pipeline the last level's file, not the statement). |
| `--pipeline tree` | Use the recursion tree at the build's pinned base hash. |
| `--tree-file` | With `--pipeline tree`, write the tree's uncompressed top proof. |

stdout carries the public output and the requested numbers; the run's progress lines go to stderr.

The default pipeline checks memory by aligned 8-byte words (the word memory format), which proves only these
syscalls yet: the halt, `memcpy` / `memmove` / `memset` and the commit syscall (the copy accelerator), `keccak256`
and ECREC. A guest that makes any other syscall cannot be proved by it: `prove-block` stops with an error naming
the syscall. A run that calls the Keccak permutation, a BLAKE3 compression, ECSM or HINT proves with
`--pipeline tree`, whose split memory takes those calls. The Print syscall proves under neither pipeline (no table
receives it), which is why the runtime's `print_string` makes no call at all. Among this repository's Rust guests
(`executor/programs/rust`) the default pipeline cannot prove `keccak_precompile` and `keccak_transcript_pattern`
(the Keccak permutation), `ecsm` (ECSM), and `hint_min` and `hint_multi` (HINT); among the assembly programs, every
one that makes those calls. A guest that panics proves under neither pipeline: the run stops at the panic. The
ethrex guest makes none of these calls on its ecrecover path: when the ECREC call bails, the key is recovered in
software. Its Keccak never takes the permutation either: the crypto provider takes it only for a buffer that
crosses a 2^32 address boundary or ends less than 136 bytes before one, and the ethrex guest copies its input onto
the heap (which ends at `0xC000_0000`) before hashing anything. A guest that hashes its private input in place can
reach it once the input is larger than about 16 MiB (the input is mapped at `0xFF00_0000`); such a run needs
`--pipeline tree`.

Both pipelines run the block's production posture. Every knob in `POSTURE`
(`prover/src/lfm/whir_block_tree.rs`) that the
environment leaves unset is set to its posture value: the table parallelism, the WHIR retention, the tree cache cap,
the executor schedule and the grind search. The `BLOCK POSTURE` lines on stderr
say what was set and what came from the environment. On the default pipeline the posture bounds a long process's
memory (the precomputed-tree cache, the WHIR retention, the tables proved at once); it changes no format and,
measured, no time. The binary compiles in jemalloc's never-purge posture. With `--pipeline tree`, the tree's
leaf count, fan-in and argue format are the block verifier's; `W3_LEAVES`, `W3_FAN_IN` and `BLOCK_WHIR_ARGUE`
(harness arms) are refused.

The compressed file's format is the CLI's constant (`whir_block_tree::DEFAULT_SHIPPED`), and it is proved at the
pinned format only (every format flag at its default). The compression knobs (`LAMBDA_VM_BLOCK_COMPRESS*`,
`prover/src/lfm/compress.rs`) default to that format; a knob that makes another file is refused. To ship the top's
file, use `--pipeline tree --tree-file` on both commands with the same format flags.

#### Running on a smaller machine

`prove-block` sizes its host memory to a target: by default the smaller of the cgroup's memory limit and the
machine's `MemTotal`, less 10 GiB. When the trace it holds would pass that target, it drops tables after committing
them and rebuilds them for the openings (live regeneration), so the same proof comes out with less memory held. To
run on a machine with less memory than it reports, or to leave room for other processes, set the target yourself:

```sh
LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB=24 cli prove-block <PROGRAM.elf> --input <BLOCK.bin> -o block.proof
```

The value is in GiB (fractions allowed); the proof's bytes do not depend on it, only the peak memory and the time.
The `BLOCK DROPS` and `BLOCK REGEN` lines on stderr say whether regeneration armed and how much it dropped. The old
name `LAMBDA_VM_BLOCK_SPILL_TARGET_GIB` is refused.

### Verify a block

```sh
cli verify-block <block.proof> <PROGRAM.elf> [--time]
```

Derives both recursion programs from the trusted ELF and the claimed block
statement under the CLI's fixed BLAKE3 format. It evaluates the first level's
instruction columns at the file's points and compares them with the digest the
last proof publishes (no commitment is recomputed), verifies the last proof
against the derived second program, checks the statement's claim, and prints
the public output. The comparison runs first, so a file whose statement is not
the one proved is refused there, as a columns digest that differs. The default
verifier reads last-level version 4 and refuses older versions by name before
derivation. Version 1 predates binding the first level by evaluation. Version 2
predates folding the lean BLAKE3 tables' tails into one chunk. Version 3 used
32-bit decompositions for the challenge sampler's range test. `--time` prints
one `VERIFY STEP:` line a step. Returns exit code `0` on success and `1` on failure.
Use `--pipeline tree` for a proof made with the tree pipeline.

The derivation runs before the proof is checked and its work grows with the block the statement states, so a
large block takes tens of seconds to verify on a many-core host. `--time` prints the verification alone, after the
file and the ELF are read.

### Count Elements

Build traces and print main-trace and aux-trace field element counts **without** running the proof step. Useful for sizing.

```sh
cargo run -p cli --release -- count-elements <PROGRAM.elf> [--private-input <FILE>]
```

## Examples

```sh
# Compile the bundled assembly tests
make compile-programs-asm

# Execute a simple program
cargo run -p cli --release -- execute executor/program_artifacts/asm/add.elf

# Generate and verify a proof
cargo run -p cli --release -- prove executor/program_artifacts/asm/add.elf -o /tmp/proof.bin
cargo run -p cli --release -- verify /tmp/proof.bin executor/program_artifacts/asm/add.elf

# Generate and verify a continuation proof
cargo run -p cli --release -- prove program.elf -o /tmp/cont.bin --continuations --epoch-size-log2 20
cargo run -p cli --release -- verify /tmp/cont.bin program.elf --continuations

# Generate a continuation proof and print total dynamic instruction count
cargo run -p cli --release -- prove program.elf -o /tmp/cont.bin --continuations --cycles

# Prove with private input and print metrics
cargo run -p cli --release -- prove program.elf -o /tmp/proof.bin --private-input input.bin --time --cycles
```

For continuation proofs, `--epoch-size-log2` is the power in `2^N` cycles. Larger
values reduce epoch count and fixed per-epoch overhead, but increase peak memory.
As rough ethrex 10-transfer distinct-account reference points from a local sweep:
`19` used about 6.9 GB peak heap, `20` about 9.5 GB, `21` about 15.8 GB, and `22`
about 26.8 GB. For a new workload, use the highest value the machine can run
without swapping.

Continuation proof bundles are self-contained for standalone verification: the
verifier needs only the proof file and the ELF. When `--private-input` is used,
the serialized proof does **not** include the raw private input bytes — it
carries only the private-input page count; the private genesis lives in
committed, bus-enforced columns the verifier never recomputes (see
`docs/continuations_design.md` §3.6). This is not a zero-knowledge guarantee,
though: committed columns are still opened at STARK query positions, so do not
treat proof files as cryptographically hiding the private input.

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
