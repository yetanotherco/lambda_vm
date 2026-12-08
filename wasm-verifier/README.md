# Lambda VM WASM STARK verifier

WebAssembly build of the Lambda VM block proof verifier (the `cli verify` logic), for browsers and Node.js,
in the shape EthProofs expects: `verify_stark(proof_bytes, vk_bytes) -> bool`.

Two builds of the same verifier:

| build | package path | threads | host requirements |
|---|---|---|---|
| one thread | `pkg/` (bundler), `pkg-node/`, `pkg-web/` | 1 | none; a drop-in for EthProofs' current loader |
| threads | `pkg-mt-web/` (web target) | rayon on Web Workers | cross-origin isolation (COOP + COEP), the verifier called from a Worker, `initThreadPool(n)` once |

## API

- `main()`: installs the panic hook. Optional (EthProofs' loader calls it after the import).
- `verify_stark(proof: Uint8Array, vk: Uint8Array): boolean`: `true` when the proof is accepted, `false` when it is
  refused. Throws on a malformed key or proof file, and on a trap (see "After a throw").
- `verify_stark_report(proof, vk): string`: JSON with `valid`, `error`, `compression`, `range`, `keyed`, the stated
  public output, the ethrex output's fields when accepted, and the verifier's step timings.
- `make_vk(elf: Uint8Array): Uint8Array`: builds `vk_bytes` from the guest ELF (the ELF plus its verifier key: the same
  prepared roots as `cli verifier-key <elf>`).
- `make_vk_with_key(elf, key)`: `vk_bytes` from the ELF and an existing `cli verifier-key` file.
- `vk_elf_blake3(vk): string`: the BLAKE3 of the ELF inside `vk_bytes` (the program identity).
- threads build only: `initThreadPool(n): Promise`.

## What `vk_bytes` is

Our verifier does not check against a small key: it derives the recursion programs from the trusted guest ELF and the
proof's statement, so the ELF itself is what the verifier must trust. `vk_bytes` is therefore:

```
b"LVMWVK01" | ELF length (u32, little-endian) | ELF | optional verifier key (`cli verifier-key` file)
```

The verifier key holds the prepared roots of the ELF's fixed columns. Without it the verifier commits those columns
itself on every proof (about 4.6 s more on one thread in WASM, 0.5 s natively). A bare ELF is also accepted as
`vk_bytes` (no key). The key binds the ELF by its BLAKE3 and the verifier format by a digest: a key for another ELF or
another verifier version is refused.

Build the key with `make_vk` (in WASM): the key's stack digests hash `usize` values at the platform's width, so a
key from the native `cli verifier-key` (64-bit) misses every entry in the 32-bit verifier, which then commits the
columns itself (correct, about 4.6 s slower on one thread).

For EthProofs this is the per-cluster-version VK upload: about 5.8 MB for `ethrex_gp2.elf`. A new guest build is a
new VK, not a new npm release. The chain configuration hash comes from the public network table (mainnet, hoodi,
sepolia); proofs for other chains are refused.

## Usage

### One thread (EthProofs' loader today)

```js
import { main, verify_stark } from '@ethproofs/lambda-vm-wasm-stark-verifier';
main();
const valid = verify_stark(proofBytes, vkBytes);
```

This blocks the calling thread for the whole verification (3-5 s on a laptop core): call it from a Worker in a page.

### Threads

```js
// In a dedicated Worker (a page's own thread cannot block on wasm atomics):
import init, { initThreadPool, main, verify_stark } from '@ethproofs/lambda-vm-wasm-stark-verifier/threads';
await init();
main();
await initThreadPool(navigator.hardwareConcurrency); // once
const valid = verify_stark(proofBytes, vkBytes);
```

What the host needs:

1. **Cross-origin isolation** (for `SharedArrayBuffer`): the page is served with
   `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` (or `credentialless`),
   so `self.crossOriginIsolated === true`. Every subresource must then be same-origin or send CORP/CORS headers.
2. **A Worker**: `verify_stark` blocks (rayon waits on atomics), which a page's main thread may not do. EthProofs'
   `use-verifier.tsx` calls `verify_stark` synchronously on the page; for the threads build it would post the proof
   and key to a Worker and await the answer.
3. **`initThreadPool(n)` once** before the first verification. It spawns `n` Web Workers through
   `new Worker(new URL('./workerHelpers.js', import.meta.url), { type: 'module' })` (wasm-bindgen-rayon); webpack 5
   and Vite bundle that worker. `pkg-mt-web/package.json` lets the worker's `import('../../..')` resolve.
4. Memory: about 0.9-1.0 GiB (one thread), 1.3-1.5 GiB (4 threads), 1.6-1.9 GiB (8 threads) and 2.0-2.8 GiB
   (16 threads) of wasm memory on current mainnet blocks: cap the pool at 8 (no faster beyond it, see below). The
   threads build declares a 4 GiB maximum, which some mobile browsers refuse.

## Measured (compression 4, mainnet blocks 26587400 / 26587430 / 26587490, `make_vk` key)

AMD 9950X, Node 22, first call / second call in one process (native `cli verify --verifier-key` on the same box:
0.71 / 0.77 / 0.79 s, 32 threads):

| build | 26587400 | 26587430 | 26587490 | wasm memory |
|---|---|---|---|---|
| one thread | 3.48 / 2.98 s | 4.65 / 4.11 s | 4.63 / 4.06 s | 0.86-0.99 GiB |
| threads, 1 | 2.95 / 2.62 s | 4.08 / 3.73 s | 3.97 / 3.63 s | 1.03-1.17 GiB |
| threads, 4 | 1.45 / 1.07 s | 1.85 / 1.52 s | 1.76 / 1.42 s | 1.26-1.51 GiB |
| threads, 8 | 1.24 / 0.83 s | 1.38 / 0.97 s | 1.41 / 0.96 s | 1.62-1.88 GiB |
| threads, 16 | 1.32 / 1.06 s | 1.61 / 1.30 s | 1.63 / 1.21 s | 1.98-2.72 GiB |

Headless Chrome on an M3 Pro (block 26587400 unless noted): one thread on the page 3.27 / 2.84 s (0.86 GiB); threads
in a Worker, 4 (block 26587430) 1.77 / 1.46 s, 8: 1.39 / 0.91 s (1.67 GiB).

Node: the one-thread `pkg-node/` loads with `require`. For threads, `node-mt.mjs` shows the glue: a Web Worker shim
on `worker_threads` (`node-globals.mjs`), `initSync`, `initThreadPool`.

### After a throw

A Rust panic aborts in WASM (a trap). The module's state (its allocator locks, a worker's stack) may then be
inconsistent: discard the module (and its workers) after a thrown error and load a fresh one. A refused proof returns
`false` and does not need this.

## Build

```sh
cargo install wasm-bindgen-cli --version 0.2.106 --locked
rustup target add wasm32-unknown-unknown --toolchain 1.94.0
rustup component add rust-src --toolchain nightly-2026-02-01
./build.sh st   # pkg/, pkg-node/, pkg-web/
./build.sh mt   # pkg-mt-web/ (nightly, build-std, shared memory)
```

The crate is a detached workspace: it never changes the main workspace's lockfile or build. Changes it needed in the
shared crates, none of which alter a native build: `web_time::Instant` instead of `std::time::Instant` (std's panics on
wasm32), `math::thread::scope` on the verifier's paths (std's natively; on wasm serial, or rayon jobs in the threads
build), jemalloc and the cluster runner left out of wasm builds, and one 32-bit overflow fixed.

The threads build replaces std's allocator (one dlmalloc behind one spin lock: eight threads ran 7x slower than one)
with sixteen dlmalloc heaps, each behind its own lock (`src/alloc.rs`).

## Tests

```sh
node test-node.cjs <vk|elf> <proof>... [--report] [--repeat N] [--make-vk out.bin]
node test-tamper.cjs <vk> <proof>        # refusals: proof, output, ELF and key bytes
node node-mt.mjs <threads> <vk> <proof>... [--report] [--repeat N]
./bench-node.sh <vk> <proof>...          # one thread and 1 / 4 / 8 threads
DATA_DIR=<dir> node test-serve.mjs       # then test-browser.html?mode=st|mt&threads=N&proof=..&vk=..
./browser-smoke.sh <dir> <proof> <vk> st|mt [threads]   # the same in headless Chrome
```

License: MIT OR Apache-2.0.
