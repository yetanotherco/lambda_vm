# ethproofs-client

Proves one Ethereum block with lambda-vm and builds its [EthProofs](https://ethproofs.org) submissions.
By default it sends nothing: it prints the three request bodies (`queued`, `proving`, `proved`) and keeps the
full `proved` body on disk.

The prover runs as the `cli` binary, as a subprocess, so the proof and its time come from the same binary
the benchmarks use. This crate has its own workspace: its HTTP client stays out of the prover's build.

## One block

```bash
# Tools: the CLI (with --features cuda on a GPU box), the converter, the guest.
cargo build --release -p cli --features cuda
(cd tooling/ethrex-block-converter && cargo build --release)
make compile-programs-rust            # executor/program_artifacts/rust/ethrex.elf

cd tooling/ethproofs && cargo run --release -- prove-block \
  --block 25368400 --cluster-id 1 \
  --elf ../../executor/program_artifacts/rust/ethrex.elf \
  --cli ../../target/release/cli \
  --converter ../ethrex-block-converter/target/release/ethrex-block-converter \
  --cache cache_mainnet_25368400.json \
  --work-dir /tmp/ethproofs
```

Steps: `queued` → witness (`--cache`, or `--rpc-url` + `--replay`, which runs
`ethrex-replay cache block <n> --rpc-url <url> --cache-dir <work>/cache`) → converter (checks the witness is
this block) → `proving` → `cli prove --compression C --time` → `cli execute --cycles` → `cli verify` (a
refused proof is never posted) → `proved`.

- `proving_time` is the CLI's `Proving time:` (the guest's execution, the base and the recursion levels).
  Fetching and converting the witness are outside it, as the API defines.
- `proving_cycles` comes from a second, untimed execution.
- `verifier_id` is `lambda-vm:elf-blake3:<BLAKE3 of the ELF>:c<profile>`: what a verifier must trust.
- `--compression` defaults to 4: about 266 KB on the median block and 294 KB on the large one, under
  300 KiB.
- `--block-modulus` defaults to 100: single-GPU clusters prove the blocks whose number is a multiple of 100.

## Submitting

Only with `--submit --base-url <https URL>` and the key in `ETHPROOFS_API_KEY` (never a flag, never a file
in the tree). Plain http is refused except to localhost. Transport errors and 5xx are retried three times;
409 (already proved) is reported, not an error.

`cluster-payload` prints the `POST /clusters` body for registering a cluster; registration itself (team,
zkVM listing, key) goes through the EthProofs team.

## Tests

`cargo test` runs against a mock API on 127.0.0.1 and fake tools (shell scripts); nothing leaves the
machine.
