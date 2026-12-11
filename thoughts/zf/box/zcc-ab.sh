#!/bin/bash
# zcc A/B on n24, one card: C = interpreter (LAMBDA_VM_ZC_COMPILED=0), Z = compiled walks, same binary.
# Steps: xcheck (25475471), per-table event timing both arms (25481021), nsys kernel sums both arms
# (25481021), then the warm series IN1 IN1 IN2 IN3 x 4 runs C Z Z C; cmp + CPU verify.
set -euo pipefail
OUT=${OUT:-/root/zf/zcc/ab}; mkdir -p $OUT; cd $OUT
CLI=/root/zf/zcc/src/target/release/cli
ELF=/root/zf/stage-v031/ethrex_gp2.elf
IN=/root/zf/v031/inB
STEPS=${STEPS:-xcheck,time,nsys,ab}
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "GPU busy used=$used apps=$apps"; exit 9; fi
cp $CLI ./cli; sha256sum cli | tee cli.sha
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda
prove() { ./cli prove $ELF --inputs "$1" --output-dir "$2" --compression 3; }
for b in 25475471 25481021 26427147; do printf '%s\n' $IN/input_$b.bin > one-$b; done
if [[ $STEPS == *xcheck* ]]; then
  rm -rf p-x; LAMBDA_VM_ZC_XCHECK=1 prove one-25475471 p-x > xcheck.log 2>&1 || echo "xcheck prove FAILED"
  echo "xcheck: $(grep -c 'ZC XCHECK' xcheck.log) lines, mismatches: $(grep -c 'same=false' xcheck.log)"; grep "ZC XCHECK" xcheck.log | tail -2
fi
if [[ $STEPS == *time* ]]; then
  for arm in C Z; do
    rm -rf t-$arm p-t-$arm; mkdir -p t-$arm
    if [ $arm = C ]; then e=0; else e=1; fi
    LAMBDA_VM_ZC_COMPILED=$e LAMBDA_VM_ZC_EXPORT=$OUT/t-$arm prove one-25481021 p-t-$arm > time-$arm.log 2>&1 || echo "time $arm FAILED"
  done
fi
if [[ $STEPS == *nsys* ]]; then
  for arm in C Z; do
    if [ $arm = C ]; then e=0; else e=1; fi
    rm -rf p-n-$arm
    LAMBDA_VM_ZC_COMPILED=$e nsys profile -o nsys-$arm --force-overwrite true -t cuda ./cli prove $ELF --inputs one-25481021 --output-dir p-n-$arm --compression 3 > nsys-$arm.log 2>&1 || echo "nsys $arm FAILED"
    nsys stats --report cuda_gpu_kern_sum --format csv nsys-$arm.nsys-rep > kern-$arm.csv 2>/dev/null || true
  done
fi
if [[ $STEPS == *ab* ]]; then
  printf '%s\n' $IN/input_25475471.bin $IN/input_25475471.bin $IN/input_25481021.bin $IN/input_26427147.bin > series
  i=0
  for arm in C Z Z C C Z Z C; do
    i=$((i+1)); if [ $arm = C ]; then e=0; else e=1; fi
    rm -rf p-$i-$arm
    LAMBDA_VM_ZC_COMPILED=$e prove series p-$i-$arm > ab-$i-$arm.log 2>&1 || echo "ab $i $arm FAILED"
    grep "BLOCK SERIES [0-9]" ab-$i-$arm.log | sed -E 's/.*input_([0-9]+).bin · levels ([0-9.]+)s · wall ([0-9.]+)s.*/'"$i $arm"' \1 \2 \3/'
  done
  for f in p-1-C/*.proof; do n=$(basename $f); for g in p-*-*/$n; do cmp -s $f $g && echo "same $n $g" || echo "DIFF $n $g"; done; done | sort | uniq -c | head -20
  for f in p-2-Z/*.proof; do /root/zf/stage-v031/cli-cpu verify $f $ELF --compression 3 > verify-$(basename $f).log 2>&1 && echo "verify $(basename $f) OK" || echo "verify $(basename $f) FAILED"; done
fi
echo "VERDICT: zcc-ab done"
