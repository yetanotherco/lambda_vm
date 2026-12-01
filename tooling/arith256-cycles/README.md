# 256-bit arithmetic calls: guest cycles

- `guest/`: a guest that runs the block guest's crypto provider (`crypto/ethrex-crypto`) and ethrex's software
  defaults on the same inputs: the MULMOD hook `mulmod256`, the MULMOD handler's work around it, and MODEXP from
  8 to 1,024 bytes. Each case checks the two answers agree, then runs once and `reps` times with a commit after
  each, so a call's cycles are the difference over `reps − 1`. It is not built by `make compile-programs-rust`.
- `executor/examples/arith256_cycles.rs`: the runner. It prints one `CASE` line a case (cycles a call and
  ARITH256 / ARITH256_WIDE / ARITH256_DIV calls a call, `ok=1` when the two answers agreed), then `DONE`.

From the repository root, with the guest sysroot built (`make prepare-sysroot`, the path the guest's
`.cargo/config.toml` names):

```sh
(cd tooling/arith256-cycles/guest && rustup run nightly-2026-02-01 cargo build --release \
    --target ../../../executor/programs/riscv64im-lambda-vm-elf.json \
    -Z build-std=core,alloc,std,compiler_builtins,panic_abort \
    -Z build-std-features=compiler-builtins-mem -Z json-target-spec --bin arith256_cycles)
cargo run --release -p executor --example arith256_cycles -- \
    tooling/arith256-cycles/guest/target/riscv64im-lambda-vm-elf/release/arith256_cycles
```

Every case's line must read `ok=1`, and the output must end with `DONE`.
