# lambda-ethproofs

Follow Ethereum mainnet heads, prove one block at a time with Lambda VM on one GPU, and verify each proof locally after posting it. Dry runs print the EthProofs request bodies with the proof summarized and save the full proved body as JSON.

## Build

From the repository root, with the CUDA build environment configured:

```bash
cargo build --release --locked -p cli --features cuda
cargo build --release --locked --manifest-path tooling/ethproofs/Cargo.toml
(cd tooling/gp2-input && cargo +nightly-2026-02-01 build --release --locked)
make executor/program_artifacts/rust/ethrex_gp2.elf
```

Put `ethrex-replay` on `PATH` or pass its binary path with `--replay`. The client uses `ethrex-replay block --no-zkvm` to fetch and cache the witness. Replay connects to a loopback relay in the client, which forwards requests to the configured RPC endpoint. The endpoint needs to serve `debug_executionWitness`. Set `CUDA_VISIBLE_DEVICES` to select the GPU. The prover uses the first visible CUDA device.

## Run

```bash
tooling/ethproofs/target/release/lambda-ethproofs \
  --rpc.http-url "$ETHPROOFS_RPC_URL" \
  --guest executor/program_artifacts/rust/ethrex_gp2.elf \
  --cli target/release/cli \
  --converter tooling/gp2-input/target/release/gp2-input
```

The client follows new heads via `--rpc.ws-url` when supplied and polls `eth_blockNumber` every 250 ms otherwise, fetching the header when the height changes. It selects observed heights divisible by `--input.block-modulus` (default 100). Witness fetching and conversion run while the resident prover handles another block. The fetcher selects the newest admitted head when several are waiting. If several inputs are ready when the GPU becomes available, the prover selects the newest eligible input. Both stages log the skipped blocks. `--block <N>` proves a single height regardless of the modulus. With `--block`, `--cache <path>` can supply a witness already on disk.

The follower announces `queued` after selecting a head for witness preparation. Witness fetching and conversion can overlap the request. A queued 409 prevents proving. The follower announces `proving` after preparing and selecting the input. Proving can overlap that request, and a proving 409 prevents publication. If a queued block is skipped or witness preparation fails, the follower logs it locally. The client uses `gp2-input` to convert the witness and sends the input to a resident `cli prove --inputs -` process. It reads the proof file and uses the proving time and cycle count from the prover in the `proved` payload. After submitting the payload or printing it in a dry run, the client verifies the proof against mainnet's chain configuration with `cli verify --verifier-key` using a key built once from the guest ELF. A verification failure logs `ETHPROOFS VERIFY FAILED AFTER POST` with the block number, proof ID if provided, and reason. The follower continues with the next block.

`--compression` takes profiles 1 through 4 and defaults to 4. `-t/--prove-timeout` bounds each proving request in seconds and defaults to 600. On deadline or prover exit, the client starts a replacement and reports the block as failed. `--one-shot` starts a fresh prover for each block. On Linux, both modes use the same prover CPU set when the client can split the available cores. The verifier uses the cores reserved for side work.

Each invocation creates a run directory under `--work-dir` (default `ethproofs-work`). Each block's directory contains the input, stage logs, and `proved_<N>.json` once the proof is ready to post. In follower mode, the client moves each resident proof from the run's `proofs/` directory into its block directory. The follower keeps the most recent 50 finished block directories and appends a timeline for each pruned directory to the run's `blocks.log`. The resident CLI writes its log at the run root.

The payload's `proving_time` is the CLI's proving clock in milliseconds. In the resident modes, one-card and pair, it starts when the block's proving begins and ends when its final proof is in memory; for a pair block it includes every attempt, retry and local fallback. It excludes input reads and stat calls, the one-card versus pair decision, the one-time pinned-pool lock that the resident process pays once, encoding, and file publication. With `--one-shot` it is `cli prove --time`'s raw levels clock, which includes the pinned-pool lock that each fresh process pays. The client logs CLI wall time separately. The client also logs witness-cache, conversion, and verification times separately. The witness-cache time includes the native replay run by `ethrex-replay`. The `verifier_id` identifies the guest ELF by its BLAKE3 digest and the compression profile. Range archives append `:range`.

## Submit

Add `--ethproofs.submit --ethproofs.api-url <API_URL> --ethproofs.cluster-id <ID>` and set `ETHPROOFS_API_KEY` or use `--ethproofs.api-token <TOKEN>`. Dry runs use cluster ID 1 when omitted. `cluster-payload` prints the body for registering a cluster.

`cargo test --manifest-path tooling/ethproofs/Cargo.toml` exercises the submission flow against a local mock server with fake proving tools.

The timeline records each observed block's UTC timestamp and the offsets for head arrival, fetch, conversion, proving, the proved post, and verification. During a dry run `proved_posted` marks when the client printed the proved payload. `verify_end` marks when the verification attempt completed, including failures.
