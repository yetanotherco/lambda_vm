# Resident block proofs

Build the detached binary on the CUDA host and deploy those same executable
bytes to both hosts. Use the same GP2 guest ELF on both.

```sh
export CUDA_HOME=/usr/local/cuda
cargo build --release --locked --features cuda --manifest-path tooling/ethproofs/Cargo.toml
```

Start the worker with its topology, worker index and fixed guest. Then start
the coordinator. Use the same topology addresses and token on both sides.
The worker gets its card ordinals from the topology. The coordinator defaults
to card 0 and compression profile 4.

```sh
ethproofs-realtime worker topology.conf 0 ethrex-gp2.elf
ethproofs-realtime follow ethrex-gp2.elf --topology topology.conf --output-dir proofs
```

Write one GP2 input path per line to `follow` on stdin. It completes each job
before reading the next one. Use a dedicated output directory per coordinator.
On verification success, job N publishes `N.proof` and prints
`PROOF N ACCEPTED public_output=...`. On failure it prints `PROOF N FAILED`,
reports the reason on stderr and continues with the next path. At EOF it exits
nonzero if a job failed. An invalid UTF-8 path line or a path longer than
4096 bytes ends the stream. Proofs are published only to unused output paths.

Use a private network or an encrypted tunnel because the session authenticates
frames and carries the inputs in plaintext. An idle connection has no job
deadline, and a newly authenticated coordinator can take it over. Both roles
release freed jemalloc pages between jobs and keep the pinned pool and CUDA
context warm. The coordinator retries a disconnected cluster exchange once
with a fresh attempt. Run the worker under a process manager that restarts it
if the watchdog exits after a driver stall.

Library callers using CUDA set `LAMBDA_VM_CARDS` before initializing CUDA
or starting either resident role.

For byte comparisons with one-shot cluster proofs, set
`LAMBDA_VM_FIXED_TRACE_HASH=1` and `LAMBDA_VM_DETERMINISTIC_GRIND=1` on both
hosts and use the same guest, input, topology and compression.

For pre-staged inputs, pass `--input-dir DIR` to the worker and name the files
by their lowercase BLAKE3 digests. The worker checks the length and digest of
each local copy and requests the input over the session when it needs it.
