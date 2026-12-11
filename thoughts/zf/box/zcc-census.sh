#!/bin/bash
# zcc census: per-program zerocheck kernel time (event-timed export) and an
# nsys kernel summary by name, one card, n24.
set -euo pipefail
OUT=/root/zf/zcc/census; mkdir -p $OUT
CLI=/root/zf/zcc/src/target/release/cli
ELF=/root/zf/stage-v031/ethrex_gp2.elf
IN=/root/zf/v031/inB
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "GPU busy used=$used apps=$apps"; exit 9; fi
cp $CLI $OUT/cli
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda
cd $OUT
for b in 25475471 25481021 26427147; do
  printf '%s\n' $IN/input_$b.bin > series-$b
  rm -rf export-$b p-$b; mkdir -p export-$b
  LAMBDA_VM_ZC_COMPILED=0 LAMBDA_VM_ZC_EXPORT=$OUT/export-$b ./cli prove $ELF --inputs series-$b --output-dir p-$b --compression 3 > export-$b.log 2>&1 || echo "export $b FAILED"
  echo "export $b rc=$? programs=$(ls export-$b/*.zc | wc -l)"
done
for b in 25475471 25481021; do
  rm -rf p-n-$b nsys-$b.*
  LAMBDA_VM_ZC_COMPILED=0 nsys profile -o nsys-$b --force-overwrite true -t cuda ./cli prove $ELF --inputs series-$b --output-dir p-n-$b --compression 3 > nsys-$b.log 2>&1 || echo "nsys $b FAILED"
  nsys stats --report cuda_gpu_kern_sum --format csv nsys-$b.nsys-rep > kern-$b.csv 2>/dev/null || true
  echo "nsys $b rows=$(wc -l < kern-$b.csv)"
done
echo VERDICT: census done
