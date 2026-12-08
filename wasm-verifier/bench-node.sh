#!/usr/bin/env bash
# Node timing matrix: the one-thread package and the threads package at
# 1 / 4 / 8 threads, each proof in a fresh process, verified twice (the first
# includes V8's tier-up), with peak memory.
#
#   ./bench-node.sh <vk> <proof>...
set -euo pipefail
cd "$(dirname "$0")"
VK=$1
shift
echo "host: $(uname -m) $(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo | cut -d: -f2), node $(node --version), load $(uptime | sed 's/.*load average[s]*: //')"
for p in "$@"; do
  node test-node.cjs "$VK" "$p" --repeat 2 | grep '^proof' | sed 's/^/st        /'
  for n in 1 4 8; do
    node node-mt.mjs "$n" "$VK" "$p" --repeat 2 | grep '^threads' | sed "s/^/mt /"
  done
done
