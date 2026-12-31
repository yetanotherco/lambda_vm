# Lambda VM

A verifiable virtual machine developed in collaboration with [Lambdaclass](https://lambdaclass.com/) and [3MI Labs](https://www.3milabs.tech/).

This open-source zkVM lets users prove the correct execution of a program over a given input stream. The prover builds a BLAKE3 WHIR base over the Goldilocks field and wraps it in two BLAKE3 recursion levels. LogUp links the execution tables.

Proof compression levels and GPU proving (`--features cuda`) are available; more proof accelerators and GPU work are under development. See the [Roadmap](#roadmap) for the full plan and how the pieces fit together.

> ⚠️ **This project is under active development and experimentation — do not use in production.**

## Roadmap

The **[public roadmap](https://yetanotherco.github.io/lambda_vm_roadmap/)** lays out what's in progress and what's planned, along with the ordering and dependencies between those workstreams.

## Getting Started

### Dependencies

- Rust 1.94.0 (pinned by `rust-toolchain.toml`; rustup installs it) and, for guest programs, the nightly toolchain `nightly-2026-02-01` with the `rust-src` component
- Clang with RISC-V target support and LLD linker (used by `make compile-programs-asm`)
  - **macOS**: `brew install llvm` (the Homebrew LLVM includes `clang` and `lld` with RISC-V support)
  - **Linux**: use LLVM 21+ from apt.llvm.org or your distribution; older distro clang packages may reject the assembly fixtures' RISC-V ISA attributes

### Dev dependencies

- Samply (To create flamegraphs) [Installation](https://github.com/mstange/samply?tab=readme-ov-file#installation)

### Setup executor

#### Install Rust

Install Rust using [rustup](https://rustup.rs/):

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Add the `rust-src` component to the pinned nightly toolchain used to build guest programs (required for building `std` for the custom RISC-V target — `make compile-programs-rust` will auto-fetch the toolchain itself):

```sh
rustup component add rust-src --toolchain nightly-2026-02-01
```

#### Compile sysroot

Some of the tests require linking with C libraries.

##### Download pre-installed C libraries

The easiest way is to let `make` do it:

```sh
SYSROOT_DIR=$HOME/.lambda-vm-sysroot make prepare-sysroot  # recommended: user-writable, no sudo
make prepare-sysroot                                       # installs to /opt (uses sudo)
```

Or do it manually:

```sh
wget https://lambda.alignedlayer.com/lambda-vm-sysroot-rv64im.tar.gz
echo "420e394a096f3859235e3a8121a8d5a10f995ac48e636e8d700f17d50803a0e7  lambda-vm-sysroot-rv64im.tar.gz" | sha256sum -c -
sudo mkdir -p /opt && sudo tar -xzf lambda-vm-sysroot-rv64im.tar.gz -C /opt
```

##### Compile them directly
    
```sh                                                
   sudo apt-get install -y autoconf automake autotools-dev curl python3 \                                           
   libmpc-dev libmpfr-dev libgmp-dev gawk build-essential bison flex \                                   
   texinfo gperf libtool patchutils bc zlib1g-dev libexpat-dev             
```    

```sh                                                                      
  git clone https://github.com/riscv/riscv-gnu-toolchain /tmp/riscv-gnu-toolchain
  cd /tmp/riscv-gnu-toolchain                                                                      
  ./configure --prefix=/opt/riscv64-newlib --with-arch=rv64im --with-abi=lp64 --disable-gdb 
  make -j$(nproc)                                                                               
```     

```sh                                                                                                                  
  mkdir -p /opt/lambda-vm-sysroot                                                     
  cp -r /opt/riscv64-newlib/riscv64-unknown-elf/include /opt/lambda-vm-sysroot/         
  cp -r /opt/riscv64-newlib/riscv64-unknown-elf/lib /opt/lambda-vm-sysroot/                
```

Then, you can check that the executor works by running:

```sh
make test-executor
```

### Using the CLI

The `cli` binary lets you execute, prove, and verify RISC-V ELF programs. Build it once with:

```sh
cargo build --release -p cli
```

The binary will be available at `target/release/cli`.

To get sample programs to work with, compile the bundled assembly tests:

```sh
make compile-programs-asm
```

This emits ELF files under `executor/program_artifacts/asm/`. They are enough for `execute`. `prove` and `verify` below use the ethrex guest `ethrex_gp2` (ethrex's guest-program-v2), built by `make compile-programs-rust`, on a mainnet block whose input `make ethrex-gp2-real-block-input` writes. With those in place, you can run the three core commands:

#### Execute

Run a program without generating a proof. Useful for sanity checks and debugging:

```sh
cargo run -p cli --release -- execute executor/program_artifacts/asm/add.elf
```

#### Prove

`cargo build --release -p cli` builds design B, the cli's default (see "Release files" below): its prove and verify need the release files of the Ethereum guest and a verifier key that pins them, and a prove without them is refused by name. The commands in this section are the general format, for any program and with no release file: build the cli with `--no-default-features` (and `--features cuda` for the card).

Generate a block proof of the execution: a BLAKE3 WHIR base and BLAKE3 recursion levels. The input is the guest's private input.

```sh
make compile-programs-rust ethrex-gp2-real-block-input
cargo run -p cli --release --no-default-features -- prove executor/program_artifacts/rust/ethrex_gp2.elf \
    --input executor/tests/ethrex_gp2_mainnet_25368371.bin -o /tmp/proof.bin
```

`make executor/program_artifacts/rust/ethrex_gp2.vkey` generates a verifier key of the general format beside the GP2 ELF (it runs `cli verifier-key` from a `--no-default-features` build). Pass it to that build's `cli verify --verifier-key`. It pins no release file, so a design B verify refuses it: design B's keys ship in the release folder (see "Release files").
Regenerate it whenever the ELF, the verifier format or the prover build changes.
The key finds a stack's roots by the stack's inputs without rebuilding its columns, so a build that changes how DECODE or ELF-page columns are built must bump the inputs digest's domain word (`stack_inputs_digest`); a pinned unit test fails until it does.

The legacy guest `executor/program_artifacts/rust/ethrex.elf` (rkyv input, e.g. `executor/tests/ethrex_empty_block.bin`) is still built and proves the same 192-byte statement.

#### Verify

Verify a proof against the trusted ELF. `verify` accepts only the ethrex guest's output, under the chain configuration hash of its network or the one given with `--chain-config-hash`. The command exits `0` on success and `1` on failure. The general format (a `--no-default-features` build):

```sh
cargo run -p cli --release --no-default-features -- verify /tmp/proof.bin executor/program_artifacts/rust/ethrex_gp2.elf
```

The block is on mainnet, so its configuration hash is built in. A block of another chain, such as the legacy guest's test-chain fixtures, needs `--chain-config-hash <HEX>` from its genesis file; see [`bin/cli/README.md`](./bin/cli/README.md#verify).

For block proofs, `cli prove --compression 1|2|3|4` selects a
compression level. The default is 1. Set `LAMBDA_VM_COMPRESSION` to choose a level without
passing the flag. The verifier reads the level from the file, and
`cli verify --compression` can require a specific level. Design B's release files are made for
compression 3 (design W, two cards) and compression 4 (one card).

`cli prove --topology` (the multi-machine coordinator) takes the same
`--compression` flag and also reads `LAMBDA_VM_COMPRESSION`. The range archive it writes
verifies with `cli verify`.

#### Release files

`cargo build --release -p cli` builds the released program: design B's proof format (the `designb-v3` feature is the cli's default; add `--features cuda` for the card). Its prove and verify read release files that are not in the repository: the K / C and piece bundle, the release macros, the ROM, the tier files and, for design W, its list. Each release's folder holds them with a README.md that names every file and the words that point at them (`LAMBDA_DESIGNB_KC_BUNDLE`, `LAMBDA_DESIGNB_MACROS`, `LAMBDA_DESIGNB_KEY`, `LAMBDA_DESIGNB_TIERS`, `LAMBDA_DESIGNB_RANGE_TIERS`, `LAMBDA_DESIGNB_W_LIST`), and the verifier keys that pin them. The release files are made for the Ethereum guest (`ethrex_gp2`): `cli prove` without them is refused by name.

ROM (read-only memory, by analogy): a pre-made table of level-1 code pieces (bodies), looked up by id, pinned by the program key and only ever read. This is not the guest program's ROM in the sense other zkVMs use the word (the table of the guest's own instructions); it holds pieces of the recursion's level-1 program.

**Another program** needs no release files. One command makes its package from its ELF, and the package is all its prover and its verifier read:

```sh
cli vm-key -o vm.key                                     # once a build: names no program
cli program-key vm.key guest.elf --digest -o guest.pkg   # the program's package, from its ELF
cli prove-program guest.pkg --input in.bin -o guest.proof --output-file out.bin
cli verify-program guest.pkg guest.proof --output-file out.bin
```

`--digest` is for a guest that hands its output, of any length, to the SDK's `lambda_vm_syscalls::output::commit_output`. The public output is then a 48-byte slot with the output's Keccak-256 digest, the output's bytes go with the proof, and the verifier hashes them itself. `verify-program` without them is refused; `--digest-only` establishes just the digest the proof states, and says that no output was checked. A guest that commits its output's own bytes, 0, 32 or 192 of them, takes `--output-len` instead.

`vm.key` holds the format, the pins of the VM's own files (an empty ROM, an empty macro library and its tier files) and the stamps of the two builds that read a package. If another build proves (one with the card), give its stamp: `cli vm-key -o vm.key --prover-stamp $(<that cli> build-stamp)`. Build the two from the same commit: nothing compares the sources behind the two stamps, and either build may make a package of that key. A package made for another build's VM key is refused by name, so make packages again after an update.

`guest.pkg` holds the program's key, with the VM key inside, the ELF and a few small files. `verify-program` binds it once and prints, for each proof, the digest of the program key it was checked against. **That digest is the one to compare** with the one a package's publisher gives. The ELF's digest, printed beside it, is not enough: the key also holds the program's prepared roots and pins its tier file, a verify trusts both, and a wrong one of either can let another program's proof pass. Trust a package as you trust the ELF: make it yourself, compare the program key's digest, or run `cli check-package guest.pkg`, which derives the roots again from the ELF, holds the tier file to the VM's own (or, for a file given with `--tiers`, derives every entry again) and refuses a difference by name. Run it with the build that verifies, with every `--input` the package was made with, and compare the program key's digest it prints with the one `verify-program` prints.

**Tier entries.** A proof is refused unless one entry of the package's tier file has room for its level 1. The VM ships one such file a compression, the same for every program, and `program-key` takes it by default and needs no input. An `--input` is run to check that its output has the form the package is for and that an entry covers it.

- Compressions 2, 3 and 4 (4 is the default): the last entry holds the most rows any run's level 1 can have in each chip, and the smaller ones only save the prover padding. That size comes from a count of level 1's parts at the format's limits, 5 % added; it is not proved, and the part a group has was fitted on runs of the Ethereum guest. It is for the statements our prover makes, in runs of up to 8 million signature recoveries (their table is the one kind the prover does not cut). No run is known that lacks an entry, but entries above about 306 million rows have not been shown to be provable on one card.
- Compression 1 is for small runs. Its final proof holds one chain, so no file can cover every size. Of 2,224 mainnet blocks tried its file covers 2,210; the other 14 are all above 36 million rows. Of runs built to be hard it covers fewer: 778 of the 1,208 cases of a public suite, and 128 of 215 in a second set. A run it lacks is refused by name: take another compression.
- A proof made on two cards is checked against two other files, a list and a pair file, made by rule too ([Making a tuned release](./docs/tuned_release.md)). `program-key` puts the VM's own in every package, `check-package` compares them with its source, and `verify-program` takes such a proof. It has compression 3, the pair file's, whatever compression the package's one-card proofs have; a proof whose header states another is refused. A verify reads both from the package's folder and holds them to the program key: the pair file to the key's pin, the list to the digest the pair file names. Nothing in `verify-program` says that this pin is the VM's own; only `check-package` compares the two files with the VM's. So run `check-package` on a package you did not make, or compare its key's digest. They do not cover the largest blocks; the coordinator proves those alone. A build of another chain setting makes packages for one card alone. To prove on two cards, start a worker and then the coordinator, both with the same package and the same topology file; the two compare their files when they connect:

  ```sh
  cli worker topology.txt 0 --package guest.pkg                                       # on the worker's card, until stopped
  cli prove-program guest.pkg --topology topology.txt --input in.bin -o guest.proof   # or --inputs LIST --output-dir DIR
  cli verify-program guest.pkg guest.proof
  ```

  Either is refused at its start if the package's list is not the one its pair file names. `prove-program` on one card needs the pair file too, though it reads no entry of it: with that file removed by hand it is refused, while a one-card proof still verifies.

  A run that is not cut in two is proved by the coordinator alone and has the package's own compression. So is one that two cards cannot prove: it has a half that the two files have no entry for, its worker's half has more tables than the coordinator takes, or it passes a cap of the format only because it is cut. The coordinator finds that out before a half is proved, says why (`CLUSTER ONE CARD`), and the worker stays for the next block. That such a block fits on one card is not shown: the largest seen at the format's caps have 449 to 775 million rows in their two halves, and nothing above an entry of 306 million has been proved on one card. No Ethereum block seen comes near: the largest half took an entry of 62.6 million. At compression 1 the one-card file does not cover every run either. The coordinator does not check the proof. `prove --topology` with files named by the environment is the way of a tuned release.
- The files are for the default chain setting only: 128 bits, BLAKE3, the cubic extension. A build with `security-160`, `blake2b-256` or `ext4` (proofs of concept) takes none of them, and `program-key` says so before anything is proved. There, make the entries you need in that build with `lean_plan ladder` and give the file with `--tiers`: it is not held to the largest run, whose size was counted for the default setting, and a run that no entry covers is refused by name. A file made under another setting is refused.

`--tiers FILE` takes another file. `program-key` and `import-release` refuse one without an entry for the largest run (at compression 1 they do not ask). Its entries are trusted as the ELF is, since a wrong one lets a false proof verify: take only a file you made, or run `check-package` on the package before you use it. For the VM's own file `check-package` compares the bytes with the file in its own source; with `--derive-tiers` it derives every entry again. The commands that make a file again are in [Making a tuned release](./docs/tuned_release.md).

`cli plan-check guest.pkg --input in.bin` says whether a proof of that input would be refused, with nothing proved: it plans the run as a card build's `prove-program` does, up to its commitments, and has the package's verifier derive all it checks before the final proof. It takes a package of any of the three forms; for a chain outside the public table give `--chain-config-hash`, as to `verify-program`. It does not see a refusal for memory, by the prover's own forecast or the machine, nor a tier file whose entries are wrong.

A process serves one program in one role. A program's decoded code and its pages of data must fit one proof group: 6 x 2^d + 8 x 2^15 x n cells, 2^d the rows of its decoded code (one an instruction, rounded up) and n its dense 256 KiB pages, against 4 x 2^27. Every program of fewer than 2^24 instructions (64 MiB of code) fits, and one of fewer than 2^25 fits with at most 1,280 dense pages. A program that does not fit is refused by its size when its key is made.

`--rom` and `--macros` take a ROM of level-1 bodies and a macro library made once for every program, in place of the VM's empty ones; `--tiers` may go with them. The bodies the program's runs need and the ROM lacks, a handful, go in `files/own-bodies.bin`, which the program key pins; a run that needs a body in neither file is proved and verified all the same: the verifier derives that body itself, as it does with no ROM, and `verify-program` prints how many it derived. `program-key`, `check-package` and `import-release` refuse a macro library that names a body its ROM lacks; `prove-program` and `verify-program` do not read the whole library, and a verify refuses the proof that uses such a record. What stays the program's own is then its key, its bundle, that file and the ELF: the ROM, the macro library and the tier file are the same bytes in every package. `check-package` takes your own copies of the two shared files, which it does not derive, and holds the rest to the ELF: with every `--input` the package was made with it derives the program's own bodies again, and refuses a file that lacks one, holds another body under its id, or holds one that no given run derives. A template that a macro or bundle record names is taken from the shared ROM alone, never from the program's own file.

**Optional, and for the Ethereum guest only: a tuned release.** Larger files, recorded once from synthetic statements and a list of blocks, let the verifier check a block of `ethrex_gp2` in 36 % to 84 % of the generic package's time (the first proof of a process gains least, the next ones most); proving time and proof size stay the same. `cli import-release` makes the same kind of package from copies of those files, each held to the release's verifier key, and `verify-program` then checks its blocks at the same speed as `verify`. [Making a tuned release](./docs/tuned_release.md) gives every input, command and digest, so that you can make one again and compare, and says what can be checked in one that someone else made.

The general format, which design B builds refuse and which refuses theirs, is still there: `cargo build --release -p cli --no-default-features`.

A design B verify needs a verifier key that pins the release files: the release folder ships one per arm and side (`<arm>-verifier-<1card|2card>.key`, arm `w` = compression 3, `u` = compression 4). Such a key is made from a key without a bundle by `lean_plan kcpin <key without a bundle> <bundle> <key>` (the prover's `lean_plan` example, as the release folder's README says); `cli verifier-key` and `make .../ethrex_gp2.vkey` make keys of the general format, which pin no release file. Take the key of whoever proved the file: a pair's coordinator proves a small block on its own card, and that file needs the 2card key. Current file versions: one card 56 (compression 4) and 57 (compression 3), two cards 0xb8, with 0xb9 on W's last level; older numbers are refused by name.

Verifying a release file of the Ethereum guest, one card, compression 4 (`$ROM`, `$MACROS` and `$GUEST` are the ROM, the release macros and the guest the release folder's README names):

```sh
LAMBDA_DESIGNB_KEY=$ROM LAMBDA_DESIGNB_MACROS=$MACROS LAMBDA_DESIGNB_TIERS=u-closing-v3.tiers \
LAMBDA_DESIGNB_RANGE_TIERS=u2-range-v3.tiers LAMBDA_DESIGNB_KC_BUNDLE=bundle-verifier-1card.bin \
cli verify block.proof $GUEST --compression 4 --verifier-key u-verifier-1card.key
```

Design W, made by a pair, compression 3:

```sh
LAMBDA_DESIGNB_KEY=$ROM LAMBDA_DESIGNB_MACROS=$MACROS LAMBDA_DESIGNB_TIERS=w-closing3-w27.tiers \
LAMBDA_DESIGNB_RANGE_TIERS=w-range-w27.tiers LAMBDA_DESIGNB_W_LIST=w-range-w27.tiers.wlist \
LAMBDA_DESIGNB_KC_BUNDLE=bundle-verifier-2card.bin \
cli verify block.proof $GUEST --compression 3 --verifier-key w-verifier-2card.key
```

A design B prove takes the same words with the prover's bundle (`bundle-prover-<1card|2card>.bin`) and without `LAMBDA_DESIGNB_KEY`; both machines of a pair take the 2card bundle.

For the full CLI reference — including private inputs, base-only format options, timing, and flamegraph profiling — see [`bin/cli/README.md`](./bin/cli/README.md).

### Writing a guest program

Guest programs are written in Rust (or RISC-V assembly) and cross-compiled to the custom RV64IM target. The guest SDK [`lambda-vm-syscalls`](./syscalls/README.md) provides the syscalls a program uses to read private input, commit public output, halt, and call precompiles like Keccak. The [`executor`](./executor/README.md) crate is what loads your compiled ELF and emits the per-instruction logs the prover consumes.

To add a new Rust guest, drop a project under `executor/programs/rust/<name>/` and run `make compile-programs-rust`. See [`executor/programs/rust/`](./executor/programs/rust/) for examples (`fibonacci`, `keccak`, `hashmap`, …).

## Design choices

- The Instruction Set Architecture is RISCV64IM
- The proof system is transparent (no trusted setup) and post-quantum secure (hash-based)
- **128-bit security target.** The weakest round is 129.06 bits under [BCHKS25 Theorem 4.6](https://www.math.toronto.edu/swastik/rs-proximity-gaps-2025.pdf#page=28)
  (mutual correlated agreement up to the Johnson radius), whose bound is proven in
  [DKT26 Theorem 5.12](https://eprint.iacr.org/2026/2056) and machine-checked in [ArkLib](https://github.com/Verified-zkEVM/ArkLib). Summing all errors in the default
  published block proof gives about 123 bits (general format, not recounted for this release). BLAKE3's 256-bit output caps the claim at 128 bits.
- The codebase of the whole project must be simple and minimalistic

## Design principles

Following [ethrex](https://github.com/lambdaclass/ethrex):

- Ensure effortless setup and execution across all target environments.
- Be vertically integrated. Have the minimal amount of dependencies.
- Have a simple type system. Avoid generics leaking over the codebase.
- Have few abstractions. Do not generalize until you absolutely need it. Repeating code two or three times can be fine.
- Prioritize code readability and maintainability over premature optimizations.

## Documentation

High-level documentation lives in [`docs/`](./docs/):

- [Overview of VM flow](./docs/general_flow.md) — the pipeline from source code to proof
- [Proof system overview](./docs/cryptography/proof_system.md) — design goals and primitives
- [Making a tuned release](./docs/tuned_release.md) — the Ethereum guest's optional release files, step by step
- [Lookup arguments](./docs/cryptography/lookup.md) — how tables are linked via LogUp
- [Recommended reading](./docs/other_resources.md) — papers and tutorials

### Specification

A formal specification of the VM is written in [Typst](https://typst.app/) under [`spec/`](./spec/) and rendered as a browsable wiki (HTML) or PDF using [`shiroa`](https://myriad-dreamin.github.io/shiroa/). With both tools installed, run `shiroa serve` from `spec/` to host the wiki locally.

See [`spec/README.md`](./spec/README.md) for full setup instructions.

## Testing

### Quick Reference

| Command | Description |
|---------|-------------|
| `make test` | Run all tests (compiles programs first) |
| `make test-fast` | Fast tests for prover, stark, and executor (skips slow tests) |
| `make test-prover` | Prover tests only |
| `make test-prover-all` | Prover tests including slow ones |
| `make test-prover-debug` | Prover tests with bus balance report (`debug-checks` feature) |
| `make test-asm` | Compile and run ASM tests |
| `make test-rust` | Compile and run Rust tests |
| `make test-executor` | Compile all programs and run executor tests |
| `make test-math-cuda` | math-cuda GPU kernel parity tests (requires NVIDIA GPU + nvcc; see GPU Tests) |
| `make test-prover-cuda` | Selected prover and STARK device tests (requires NVIDIA GPU + nvcc) |
| `make test-prover-comprehensive-cuda` | Production-posture proof through the CUDA levels driver |
| `make build` | Build all workspace crates |
| `make check` | Check all crates (faster than build, no codegen) |
| `make clippy` | Run clippy on all crates |
| `make fmt` | Format all code |
| `make lint` | Run fmt check + clippy |

### Full Test Suite

To run all tests across the project use

`make test`

### ASM Tests

In order to add a new asm test you should add the `.s` file under `executor/programs/asm`
Then add its name to `EXIT_ZERO_PROGRAMS` in `executor/tests/asm.rs`

To run them you can use

`make test-asm`

This will compile them and run the tests

### Rust Tests

In order to add a new rust test you should add the cargo project under `executor/programs/rust` as a new directory.
The folder should have the same name as the `Cargo.toml` program name.
Then add the corresponding test under `executor/tests/rust.rs`

You can run it with

`make test-rust`

### GPU Tests

The CUDA test groups run only on a machine with an NVIDIA GPU and `nvcc`:

- `make test-math-cuda` — GPU-vs-CPU kernel parity (NTT, LDE, barycentric, FRI, …)
- `make test-multilinear-cuda` — multilinear crate device tests (`.config/cuda-multilinear-tests.txt`)
- `make test-prover-cuda` — device test selection in `.config/cuda-prover-tests.txt`
- `make test-prover-comprehensive-cuda` — production-posture proof through the CUDA levels driver
- `make test-cluster-cuda-smoke` — a TCP range proof and one-window blocks, compared with the local proof

The dedicated box targets `make test-cluster-cuda` and `make test-prover-identities-cuda`
run their full scenario lists.

The kernels are AOT-compiled by `nvcc` into native cubin (SASS) for the host GPU's real arch
(detected via `nvidia-smi`, or overridden with `CUDARC_NVCC_ARCH`), not PTX. This sidesteps the
PTX-ISA JIT version check, so a CUDA toolkit *newer* than the driver still loads and runs — no
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION` and no need to hand-match the toolkit to the driver. The only
requirement is that the toolkit knows the GPU's compute capability (a too-old toolkit fails loudly
at `nvcc` build time). cudarc's host-side driver-API symbol set is likewise pinned to a safe floor
(`cuda-12080`) in `crypto/math-cuda/Cargo.toml`, so no `CUDARC_CUDA_VERSION` env is needed either.
That pin makes the GPU path require a driver of CUDA >= 12.8 (driver branch 570+ — any
Blackwell-capable driver qualifies); on an older driver cudarc's eager symbol resolution aborts at
CUDA init rather than falling back to CPU.
These groups run automatically on a rented GPU in the merge queue via
`.github/workflows/gpu-tests.yml` (which filters offers on `cuda_max_good`).

## Benchmarking & Profiling

To profile proof generation for a RISC-V ELF through the CLI, use the profiling
scripts.

```sh
scripts/profiling/flamegraphs.sh program.elf
```

For a quick GPU microbench (requires an NVIDIA GPU + `nvcc`):

```sh
make bench-math-cuda
```

## Debug Checks

The `debug-checks` cargo feature enables extra runtime diagnostics for the proof system:

- **Bus balance report**: After proving, prints whether each LogUp bus is balanced (sum of all interactions equals zero).
- **Bus mismatch analysis**: When a bus is imbalanced, identifies which rows/tables have orphan or mismatched interactions.
- **Constraint validation**: Runs `validate_trace` to check that all AIR constraints evaluate to zero on the trace.

To run prover tests with debug output:

```sh
make test-prover-debug
```

Or enable it directly:

```sh
cargo test --release -p lambda-vm-prover --features debug-checks -- --nocapture
```

The feature is defined in `crypto/stark/Cargo.toml` and forwarded through `prover/Cargo.toml`. It has zero overhead when disabled.

## Acknowledgements

This project would not be possible without the contributions made by various teams who developed the core cryptographic primitives and designs and we have learnt and drawn inspiration from them.

- [Starkware](https://starkware.co/)
- [Cairo](https://eprint.iacr.org/2021/1063)
- [Miden](https://github.com/0xMiden/miden-vm)
- [Zisk](https://github.com/0xPolygonHermez/zisk/tree/main)
- [Plonky3](https://github.com/Plonky3/Plonky3)
- [Polygon](https://polygon.technology/)
- [Lean Ethereum](https://leanroadmap.org/)
- [Risc0](https://github.com/risc0/risc0)
- [SP1](https://github.com/succinctlabs/sp1)
- [Valida](https://github.com/valida-xyz/valida)
- [Pico](https://github.com/brevis-network/pico)
- [AirBender](https://github.com/matter-labs/zksync-airbender)
- [Constantine](https://github.com/mratsim/constantine)
- [Jolt](https://github.com/a16z/jolt)
- [Neptune - TritonVM](https://github.com/TritonVM/triton-vm)
- [Winterfell](https://github.com/facebook/winterfell)
- [Stwo](https://github.com/starkware-libs/stwo)
- [Aztec](https://github.com/AztecProtocol)

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.

