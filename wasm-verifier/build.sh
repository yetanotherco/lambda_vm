#!/usr/bin/env bash
# Build the wasm verifier packages.
#
#   ./build.sh st   one thread (stable 1.94.0): pkg/ (bundler, what EthProofs
#                   imports today), pkg-node/ (Node, CommonJS), pkg-web/
#   ./build.sh mt   threads (nightly + build-std, wasm-bindgen-rayon):
#                   pkg-mt-web/ (web target: browsers, bundlers, and node-mt.mjs)
#
# Needs wasm-bindgen-cli 0.2.106 (`cargo install wasm-bindgen-cli --version
# 0.2.106 --locked`) and the wasm32-unknown-unknown target. wasm-opt is used
# when found.
set -euo pipefail
cd "$(dirname "$0")"

NAME=lambda_vm_wasm_stark_verifier
MODE=${1:-st}
NIGHTLY=${NIGHTLY:-nightly-2026-02-01}

opt() {
  if command -v wasm-opt >/dev/null; then
    wasm-opt -O3 --enable-bulk-memory --enable-threads --enable-mutable-globals \
      --enable-nontrapping-float-to-int --enable-sign-ext "$1" -o "$1.opt" && mv "$1.opt" "$1"
  fi
}

case "$MODE" in
st)
  # An 8 MiB main stack (the linker's default is 1 MiB), as a native main thread has.
  RUSTFLAGS='-C link-arg=-zstack-size=8388608' \
    cargo +1.94.0 build --release --target wasm32-unknown-unknown
  WASM=target/wasm32-unknown-unknown/release/$NAME.wasm
  for t in bundler:pkg nodejs:pkg-node web:pkg-web; do
    wasm-bindgen --target "${t%%:*}" --out-dir "${t##*:}" "$WASM"
    opt "${t##*:}/${NAME}_bg.wasm"
  done
  # The nodejs target is CommonJS; the package root is an ES module package.
  printf '{ "type": "commonjs", "main": "%s.js" }\n' "$NAME" > pkg-node/package.json
  ;;
mt)
  # Shared memory up to 4 GiB (the wasm32 ceiling); each worker's stack 8 MiB.
  # The linker flags make the memory shared and imported, and export the TLS
  # symbols wasm-bindgen's thread support initialises per worker. Main stack 8 MiB.
  RUSTFLAGS='-C target-feature=+atomics,+bulk-memory,+mutable-globals -C link-arg=-zstack-size=8388608 -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=4294967296 -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base' \
    cargo "+$NIGHTLY" build --release --target wasm32-unknown-unknown --features "threads${EXTRA_FEATURES:+,$EXTRA_FEATURES}" \
    --target-dir target-mt -Z build-std=panic_abort,std
  WASM=target-mt/wasm32-unknown-unknown/release/$NAME.wasm
  OUT=${MT_OUT:-pkg-mt-web}
  wasm-bindgen --target web --out-dir "$OUT" "$WASM"
  opt "$OUT/${NAME}_bg.wasm"
  # wasm-bindgen-rayon's worker imports the package by its directory
  # (`import('../../..')`): a manifest naming the entry lets bundlers (and
  # test-serve.mjs) resolve it.
  cat > "$OUT/package.json" <<JSON
{
  "name": "lambda-vm-wasm-stark-verifier-threads",
  "type": "module",
  "main": "${NAME}.js",
  "types": "${NAME}.d.ts",
  "sideEffects": ["./snippets/*"]
}
JSON
  ;;
*)
  echo "usage: $0 st|mt" >&2
  exit 2
  ;;
esac
ls -l pkg*/"${NAME}"_bg.wasm
