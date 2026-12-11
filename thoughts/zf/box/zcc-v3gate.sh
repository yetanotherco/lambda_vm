#!/bin/bash
# zcc v3 gate on n24: xcheck (25475471) with the all-nodes rounds, then nsys on 25481021 with the
# compiled rounds one node a block row (ROUNDV=0, v2) vs every node a thread (ROUNDV=1, v3).
set -euo pipefail
OUT=${OUT:-/root/zf/zcc/v3gate}; mkdir -p $OUT; cd $OUT
ELF=/root/zf/stage-v031/ethrex_gp2.elf; IN=/root/zf/v031/inB
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "GPU busy used=$used apps=$apps"; exit 9; fi
cp /root/zf/zcc/src/target/release/cli ./cli; sha256sum cli | tee cli.sha
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda
for b in 25475471 25481021; do printf '%s\n' $IN/input_$b.bin > one-$b; done
rm -rf p-x; LAMBDA_VM_ZC_XCHECK=1 ./cli prove $ELF --inputs one-25475471 --output-dir p-x --compression 3 > xcheck.log 2>&1 || echo "xcheck FAILED"
echo "xcheck mismatches: $(grep -c 'same=false' xcheck.log)"; grep "ZC XCHECK" xcheck.log | tail -1
/root/zf/stage-v031/cli-cpu verify p-x/001-input_25475471.proof $ELF --compression 3 > verify-x.log 2>&1 && echo "verify xcheck proof OK" || echo "verify FAILED"
for v in 0 1; do
  rm -rf p-n-$v
  LAMBDA_VM_ZC_ROUNDV=$v nsys profile -o nsys-$v --force-overwrite true -t cuda ./cli prove $ELF --inputs one-25481021 --output-dir p-n-$v --compression 3 > nsys-$v.log 2>&1 || echo "nsys $v FAILED"
  nsys stats --report cuda_gpu_kern_sum --format csv nsys-$v.nsys-rep > kern-$v.csv 2>/dev/null || true
  /root/zf/stage-v031/cli-cpu verify p-n-$v/001-input_25481021.proof $ELF --compression 3 > verify-$v.log 2>&1 && echo "verify ROUNDV=$v OK" || echo "verify ROUNDV=$v FAILED"
done
for v in 0 1; do echo "ROUNDV=$v"; grep -E "zc[rv]_(a7ac|448c|3f57)|zc_round_gruen|zc_grid01" kern-$v.csv | awk -F, '{printf "  %-30s %8.3f s %s\n", $9, $2/1e9, $3}'; done
echo "VERDICT: v3gate done"
