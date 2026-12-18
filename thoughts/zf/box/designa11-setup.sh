#!/bin/bash
# Design A11 box setup (one owner): toolchain + apt. The tree is rsynced to /root/zf/designA11/wt by the lane.
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root
mkdir -p /root/zf/designA11
echo "SETUP $(date -u +%FT%TZ) start"
export DEBIAN_FRONTEND=noninteractive
(apt-get update -y -q && apt-get install -y -q build-essential pkg-config libssl-dev clang libclang-dev cmake rsync time zstd protobuf-compiler) > /root/zf/designA11/apt.log 2>&1 || echo "SETUP apt partial (see apt.log)"
if ! command -v rustup > /dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none --profile minimal > /root/zf/designA11/rustup.log 2>&1
fi
rustup toolchain install 1.94.0 --profile default > /root/zf/designA11/toolchain.log 2>&1
rustup default 1.94.0 >> /root/zf/designA11/toolchain.log 2>&1
cargo --version; nvcc --version | tail -1
echo "VERDICT: SETUP DONE $(date -u +%FT%TZ)"
