#!/bin/bash
# Lane gkrtail: build and run the small-round microbench on an idle card. Timing only.
set -euo pipefail
D=/root/zf/gkrtail
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "GPU busy: $used MiB, $apps apps"; exit 9; fi
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
$NVCC -O3 -std=c++17 -arch sm_120 -DLAMBDA_VM_EXT4 -I$D/kernels $D/gkr2_tailbench.cu -o $D/tb 2>&1 | grep -v "warning\|^$" | head -20 || true
$D/tb | tee $D/tb.log
