# GPU profiling toolkit

Tooling for profiling the CUDA prover on the dedicated RTX 5090 box: this
directory is the executable part of the profiling methodology (measure with
`run_profile.sh`, rank phases by `phase_busy.md`, then drill into kernels).

## One-time machine setup

```bash
scripts/profiling/setup_machine.sh   # apt tooling, nsight, perf/eBPF perms — then REBOOT
```

Prereqs handled elsewhere: NVIDIA driver, and the build toolchain + guest
programs per `scripts/SERVER_SETUP.md` (`make compile-programs-asm`, etc.).
On Blackwell (RTX 5090, sm_120) CUDA ≥ 12.8 and nsys/ncu ≥ 2025.1 are hard
requirements.

## Before every session

```bash
sudo scripts/profiling/bench_mode.sh on   # lock SM clocks, persistence, governor
```

`bench_mode.sh off` restores defaults. Numbers taken with floating clocks are
not comparable across sessions.

## The main entry point

The ethrex transfer fixtures are generated, not checked in — build one first:

```bash
( cd tooling/ethrex-fixtures && cargo build --release )
tooling/ethrex-fixtures/target/release/ethrex-fixtures 5 executor/tests/ethrex_5_transfers.bin distinct
```

```bash
# Three BLAKE3 levels runs with timing logs and GPU utilization:
scripts/profiling/run_profile.sh executor/program_artifacts/rust/ethrex.elf \
  --private-input executor/tests/ethrex_5_transfers.bin

# the real workload, plus an nsys-traced run and the per-phase GPU-busy report:
scripts/profiling/run_profile.sh --nsys \
  executor/program_artifacts/rust/ethrex.elf \
  --private-input executor/tests/ethrex_5_transfers.bin

```

Each invocation produces a self-contained bundle under
`reports/<workload>_<sha>_<timestamp>/`:

| file | what |
|---|---|
| `env.json` | driver, clocks, sha, env — the context that makes numbers comparable |
| `run<N>.log` | proof results, level timings and diagnostic output |
| `util_run<N>.csv` | GPU utilization and VRAM samples |
| `nsys_report.nsys-rep` | open in the Nsight Systems GUI (scp to a laptop) |
| `nsys_stats.txt` | stock nsys summaries (kernels, memcpy, API, NVTX) |
| `phase_busy.md` | **the ranking input**: per-phase GPU busy %, memcpy, top kernels |

How to read `phase_busy.md`: a phase with low busy% is host-bound — fix
pipeline/overlap/syncs, don't touch its kernels. A phase with high busy% is
kernel-bound — take its top kernels to Nsight Compute.

## What each column means

`phase_busy.md` (from the nsys sqlite export; only exists with `--nsys`):

| column | meaning |
|---|---|
| `wall ms` | union of that phase's NVTX windows (merged if overlapping) |
| `kernel-sum ms` | sum of kernel durations **attributed by correlation ID to launches made inside the phase** — can exceed wall when streams overlap |
| `gpu-busy ms / busy%` | union coverage of kernel intervals clipped to the phase windows — the honest "GPU was doing *something*" number; the one to rank phases by |
| `h2d / d2h ms/MiB` | memcpy time and volume attributed to the phase |

The two GPU numbers answer different questions: `gpu%` (NVML) is a cheap
always-on sanity signal; `busy%` (nsys) is the precise one — trust it when
they disagree. Attribution is by *launch site*, so async kernels count toward
the phase that enqueued them even if they execute later.

## Reference: scripts and knobs

| script | what it does / flags |
|---|---|
| `run_profile.sh [opts] <elf> [--private-input <bin>]` | the bundle. `--runs N` (default 3; run 1 reflects a cold process), `--nsys`, `--gpu-metrics` (needs the counters permission), `--out DIR`, `--no-build`. Env: `PROFILE_FEATURES` (default `nvtx,jemalloc-stats`), `EXTRA_PROVE_ARGS` |
| `flamegraphs.sh [opts] <elf> …` | on-CPU + off-CPU SVGs. `--offcpu-secs N` overrides the capture window, `--skip-offcpu`, `--no-build` |
| `bench_mode.sh on [mhz] / off` | lock/unlock SM clocks (default 90% of max), persistence, governor |
| `capture_env.sh` | env JSON to stdout — attach to anything you measure by hand |
| `phase_table.py [--util u.csv]… tl.json…` | aggregate timelines; `--instances LABEL` adds per-instance tables for deeper repeated spans, `--min-pct X` hides noise rows |
| `nsys_phase_busy.py report.sqlite [--top N]` | the GPU busy report from `nsys export --type sqlite` |
| `h2d_histo.py report.sqlite` | H2D/D2H bytes grouped by (phase, innermost NVTX range, transfer size) — names the dominant uploaders inside a phase. Prints the top 20 per direction |
| `nvml_sampler.py -o out.csv [-i 0.1]` | standalone 10 Hz GPU util sampler (epoch-ns timestamps, aligns with span `start_ns`) |
| `timeline_to_perfetto.py tl.json > trace.json` | span tree for ui.perfetto.dev |

Environment variables the tooling understands:

| var | effect |
|---|---|
| `LAMBDA_VM_TIMELINE_JSON=<path>` | records a span timeline in tools that emit instruments JSON |
| `LAMBDA_VM_NSYS_CAPTURE_SPAN=<label>` | cuProfilerStart/Stop around that span → with `run_profile.sh --nsys`, capture only that window (`epoch_prove`, `rounds_2to4`, …) |
| `LAMBDA_VM_NVTX_LIB=<path>` | where to dlopen `libnvToolsExt.so.1` from |
| `LAMBDA_VM_NVCC_LINEINFO=1` | build cubins with SASS→source mapping for ncu |

Useful prover knobs for A/B experiments: `LAMBDA_VM_GPU_LDE_THRESHOLD`,
`LAMBDA_VM_GPU_BARY_THRESHOLD`, `LAMBDA_VM_VRAM_BUDGET_MB`, `TABLE_PARALLELISM`.

Residency knob: `LAMBDA_VM_GPU_DEVICE_ONLY_THRESHOLD=<lde_size>`, the minimum LDE
size for the device-only envelope (default 2^19), independent of
`LAMBDA_VM_GPU_LDE_THRESHOLD`. Raise it to shed device-only tables without
giving up GPU commits.

### Diagnostics build

The words below force a host path, cross-check the card against the host, or
perturb a run to measure something. A release build never reads them. Build with
the `diagnostics` feature to use them, for example
`cargo build --release -p cli --features cuda,diagnostics` (`test-faults`
implies it). `make check-production-binaries` refuses a shipped binary with it.
Each word is on when set to anything but empty or `0`, unless it takes a value.

| var | effect |
|---|---|
| `LAMBDA_VM_NO_GPU_SUMCHECK` | sumcheck rounds on the host |
| `LAMBDA_VM_NO_GPU_WHIR_FOLD` | WHIR folds on the host |
| `LAMBDA_VM_NO_GPU_MLE_EVAL` | multilinear evaluations on the host |
| `LAMBDA_VM_NO_GPU_GKR` | GKR trees on the host |
| `LAMBDA_VM_NO_GPU_COLUMNS` | no column store on the card |
| `LAMBDA_VM_NO_GPU_FACTORS` | a table's factors built on the host instead of on the card from its base columns |
| `LAMBDA_VM_NO_GPU_WHIR_COMMIT` | WHIR commit trees on the host |
| `LAMBDA_VM_NO_GPU_OPEN` | openings of host-built factors on the host |
| `LAMBDA_VM_NO_GPU_LOGUP` | the LogUp auxiliary build on the CPU |
| `LAMBDA_VM_NO_GPU_GRIND` | the proof-of-work nonce search on the CPU (times the grind on its own) |
| `LAMBDA_VM_DISABLE_GPU_COMPOSITION` | the composition accumulated on the CPU |
| `LAMBDA_VM_DISABLE_DEVICE_ONLY` | the round-1 LDE brought back to the host |
| `LAMBDA_VM_TOP_PATHS_HOST` | kept-top paths of codewords on the card re-hashed on the host (the fallback; the block prints a WARN line with its seconds) |
| `LAMBDA_VM_GPU_XCHECK` | after each table, re-run the composition consistency check; on a mismatch recompute each device stage on the host, name the one that diverged, and abort |
| `LAMBDA_VM_ARGUE_XCHECK` | every value the card computes for the argue recomputed on the host and compared |
| `LAMBDA_VM_ARGUE_FUSED_XCHECK` | the fused argue rounds checked against the unfused ones |
| `LAMBDA_VM_ARGUE_GKR_GRUEN_XCHECK` | each Gruen GKR round checked against the plain program |
| `LAMBDA_VM_EXEC_PAD_PROBE=<executor bytes>,<walker bytes>[,w\|r]` | the executor and each walker write (or read, `r`) that many dead bytes a cycle, to price a byte a cycle on each thread; the tables are the same |
| `W3_PROBE_FIRST_GROUPS=g,g,…` | phase B takes these groups first; every order proves the same bytes |

### Reports (`LAMBDA_VM_TRACE`)

Any build prints these when `LAMBDA_VM_TRACE=<comma list>` names them; none
moves a proof byte: `argue-rounds`, `card`, `head`, `memlog`, `open` (synchronizes
the card), `placement`, `prefix-check`, `schedstat`, `split`, `uploads`, `walk`.
The list with one line each is in `crypto/math/src/trace.rs`.

## Proof profiles

The run log contains BLAKE3 levels timings. Use `--nsys` to capture GPU activity.

## The `nvtx` cargo feature

`run_profile.sh` builds the cli with `--features nvtx,jemalloc-stats`. The
`nvtx` feature (cli → prover → stark → math-cuda) does three things:

1. every `instruments` span (prover phases) becomes an NVTX range, so Nsight
   timelines carry the same names as the phase table;
2. finer `gpu_span!` ranges appear nested inside those phase ranges;
3. `LAMBDA_VM_NSYS_CAPTURE_SPAN=<label>` brackets that span with
   cuProfilerStart/Stop, gating `nsys --capture-range=cudaProfilerApi` (used
   automatically by `run_profile.sh --nsys` when the env var is set).

The bindings dlopen `libnvToolsExt` at runtime (`crypto/math-cuda/src/nvtx.rs`);
without the library or without an attached profiler everything is a cheap no-op.
Without the feature it compiles to nothing.

CUDA-version caveat: toolkits ≥ 12.9 no longer ship `libnvToolsExt` (NVTX v2
was removed; only the v3 headers remain). `setup_machine.sh` handles it by
installing `cuda-nvtx-12-8` alongside whatever toolkit is present; the
`LAMBDA_VM_NVTX_LIB` env var overrides the library path if it lives somewhere
unusual. Verify ranges actually appear in the first nsys report — a missing
library no-ops silently by design.

## Nsight Compute (kernel deep dives)

Only for kernels that `phase_busy.md` proved dominant in a GPU-bound phase,
and never for timing (ncu replays kernels — durations are meaningless there):

```bash
# rebuild cubins with SASS→source line mapping (does not change codegen):
LAMBDA_VM_NVCC_LINEINFO=1 cargo build --release -p cli --features nvtx,jemalloc-stats

ncu --set full -k 'regex:ntt_dit|keccak' --launch-skip 20 --launch-count 10 \
  -o reports/ncu_ntt ./target/release/cli prove <elf> ...
```

## CPU flamegraphs

```bash
# on-CPU + off-CPU SVGs for one workload, in one command:
scripts/profiling/flamegraphs.sh executor/program_artifacts/rust/ethrex.elf \
  --private-input executor/tests/ethrex_5_transfers.bin
```

Produces `oncpu.svg` (perf, 997 Hz, frame-pointer stacks: host work between
kernel launches — serialization, transposes, Fiat-Shamir, staging copies) and
`offcpu.svg` (offcputime-bpfcc: where threads *wait* — `cuStreamSynchronize`,
futexes; invisible in the on-CPU graph). Read them against `phase_busy.md`:
low GPU busy% + little on-CPU time in a phase = blocked time, and the off-CPU
graph names the stack. For an interactive view, `samply record
./target/release/cli prove <elf> ...` opens the Firefox profiler UI.

## Troubleshooting

- **No NVTX ranges in the nsys report** (`nsys_phase_busy.py` warns): the
  binary didn't find `libnvToolsExt.so.1`. Check `LAMBDA_VM_NVTX_LIB` /
  `~/nvtx/` — a missing library no-ops silently by design.
- **GPU fallback**: use `make test-prover-identities-cuda` to check host and
  card proof parity.
- **Empty `offcpu.folded`**: rerun with `--offcpu-secs <prove seconds + 10>`;
  the bcc tool needs `linux-headers` for the running kernel.
- **`Proving time` jitter above ~1%**: clocks aren't locked (`bench_mode.sh
  on`) or something else is running on the box; check
  `nvidia-smi -q -d PERFORMANCE` for throttle reasons.
- **Spans from concurrent threads** (e.g. the epoch-pipeline branch): the
  tree in `phase_table.md` mis-nests spans recorded on different threads
  (order-based reconstruction, no tid in `SpanRecord`). The per-instance
  tables and everything nsys-side stay correct — use those.

## Not yet built (next steps on the box)

- kernel microbenchmark harness with CUDA events (plan §10) — needs GPU
  iteration to be worth writing;
- nightly regression cron (plan §2.5) — depends on the microbench.
