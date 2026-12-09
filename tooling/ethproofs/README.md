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

Put `ethrex-replay` on `PATH` or pass its binary path with `--replay`. The client uses `ethrex-replay block --no-zkvm` to fetch and cache the witness. Replay connects to a loopback relay in the client, which forwards requests to the configured RPC endpoint over one pooled upstream connection, one request a local connection, bodies up to 16 KiB (larger ones get 413), at most 8 requests at once per relay and 32 relay workers in the process (more get 503 at once; reaching 32 prints `ETHPROOFS ALERT relay workers stuck`, at most once a minute); every read, write and forward of the relay ends by the witness stage's deadline. The endpoint needs to serve `debug_executionWitness`. Set `CUDA_VISIBLE_DEVICES` to select the GPU. The prover uses the first visible CUDA device.

## Run

```bash
export ETHPROOFS_RPC_URL=...      # the HTTP RPC endpoint
tooling/ethproofs/target/release/lambda-ethproofs \
  --guest executor/program_artifacts/rust/ethrex_gp2.elf \
  --cli target/release/cli \
  --converter tooling/gp2-input/target/release/gp2-input
```

Secrets come from the environment only, never from argv: `ETHPROOFS_RPC_URL` (HTTP RPC), `ETHPROOFS_RPC_WS_URL` (WebSocket RPC) and `ETHPROOFS_API_KEY`. `--rpc.http-url` and `--rpc.ws-url` accept only a URL without a path, query or credentials, such as a local node's; the client refuses any other on the command line. Child processes get none of the three variables.

The client follows new heads over the WebSocket RPC when one is set and polls `eth_blockNumber` every 250 ms otherwise, fetching the header when the height changes. While a selected height is the tip, the poller reads its header on every poll, so a block replaced at that height is admitted. If no new head arrives for 90 seconds, the client logs `ETHPROOFS NO NEW HEAD`, forgets the highest head seen (so a wrong, too-high number cannot stop it) and, over WebSocket, reconnects; a subscription not acknowledged within 10 seconds also reconnects. It selects observed heights divisible by `--input.block-modulus` (default 100). Witness fetching and conversion run while the resident prover handles another block. No stage waits for the next one: a head the fetcher has not taken yet gives way to a newer head, a prepared input the prover has not taken gives way to a newer input, and at most four proofs wait for the publisher. Each skipped block is logged. `--block <N>` proves a single height regardless of the modulus, through the same stages, so its status posts never hold it up either; the exit status is non-zero when the block failed. With `--block`, `--cache <path>` can supply a witness already on disk for a dry run; the client refuses to submit a proof from a cache, since only the RPC can confirm the block is canonical.

The follower announces `queued` after selecting a head for witness preparation and `proving` when proving starts. Status posts run on their own threads and never hold up fetching or proving; when they fall behind, a waiting post gives way to a newer block's, with a log line. Neither the prover nor the publisher waits for a status answer. A queued 409 that has arrived when the prover selects the input prevents proving, and a queued or proving 409 that has arrived before a `proved` send, retries included, stops publication; the client checks the replies just before each send and never waits for one. A failed, dropped or unanswered status post does not stop the block. The selected head's hash, the converted block's hash and the hash in the proof's public output must agree: a witness for another block is refused before the proving post, unless the chain confirms it is the canonical block that replaced the head, which is then proved. The canonical hash is read again before every `proved` send, retries included; a failed read is retried within the post's 60-second budget, each attempt (connect included) capped by what is left of it, and only a different hash returned by the node drops the proof. If the budget runs out with no answer, that block's publication attempt ends with a `Block N failed` line; the proof and its `proved_<N>.json` stay on disk in the block's directory. When a finished proof is dropped because its block was replaced, the client logs `ETHPROOFS SKIP REORG` with the canonical hash and does not prove that block; the next selected head is proved. If a block is skipped or witness preparation fails, the follower logs it locally. Every fifth failed block in a row, with no block published in between, it prints one `ETHPROOFS ALERT` line with the count and the last error, and keeps going. The client uses `gp2-input` to convert the witness and sends the input to a resident `cli prove --inputs -` process. It reads the proof file and uses the proving time and cycle count from the prover in the `proved` payload. After submitting the payload or printing it in a dry run, the client verifies the proof against mainnet's chain configuration with `cli verify --verifier-key` using a key built once from the guest ELF. A verification failure logs `ETHPROOFS VERIFY FAILED AFTER POST` with the block number, proof ID if provided, and reason. The follower continues with the next block.

`--compression` takes profiles 1 through 4 and defaults to 4. `-t/--prove-timeout` bounds each proving request in seconds and defaults to 600. On deadline or prover exit, the client starts a replacement and reports the block as failed. `--one-shot` starts a fresh prover for each block. On Linux, both modes use the same prover CPU set when the client can split the available cores. The verifier uses the cores reserved for side work.

Each invocation creates a run directory under `--work-dir` (default `ethproofs-work`). Each block's directory contains the input, stage logs, and `proved_<N>.json` once the proof is ready to post. In follower mode, the client moves each resident proof from the run's `proofs/` directory into its block directory. The follower keeps the most recent 50 finished block directories and appends a timeline for each pruned directory to the run's `blocks.log`. The resident CLI's output goes to `resident.log` at the run root, one file for every restart of the prover. `resident.log` and `blocks.log` move to `<name>.1` past 64 MiB, replacing the previous one. The client removes a run directory only when its start fails before the verifier key is built (pinning the guest or `cli`); from the key on, a failed start keeps it for its logs, and a run never removes it. Give each deployment a fresh `--work-dir`, or remove old `run-*` directories by hand once their client has stopped.

The payload's `proving_time` is the CLI's proving clock in milliseconds. In the resident modes, one-card and pair, it starts when the block's proving begins and ends when its final proof is in memory; for a pair block it includes every attempt, retry and local fallback. It excludes input reads and stat calls, the one-card versus pair decision, the one-time pinned-pool lock that the resident process pays once, encoding, and file publication. With `--one-shot` it is `cli prove --time`'s raw levels clock, which includes the pinned-pool lock that each fresh process pays. The client logs CLI wall time separately. The client also logs witness-cache, conversion, and verification times separately. The witness-cache time includes the native replay run by `ethrex-replay`. The `verifier_id` identifies the guest ELF by its BLAKE3 digest and the compression profile. At start the client copies the guest ELF and the `cli` into the run's `pinned/` directory, named by their digests, and uses those copies for the key, every prover process and verification, so rebuilding either original does not change a running client. Range archives append `:range`.

## Submit

Add `--ethproofs.submit --ethproofs.api-url <API_URL> --ethproofs.cluster-id <ID>` and set `ETHPROOFS_API_KEY`. Dry runs use cluster ID 1 when omitted. `cluster-payload` prints the body for registering a cluster.

`cargo test --manifest-path tooling/ethproofs/Cargo.toml` exercises the submission flow against a local mock server with fake proving tools.

The timeline records each observed block's UTC timestamp and the offsets for head arrival, fetch, conversion, proving, the proved post, and verification. During a dry run `proved_posted` marks when the client printed the proved payload. `verify_end` marks when the verification attempt completed, including failures.
