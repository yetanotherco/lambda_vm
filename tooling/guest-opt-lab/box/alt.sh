#!/bin/bash
# alt.sh <tag> <block> <reps> <variant>... : like prove.sh but one line per timed proof, for alternating schedules
set -uo pipefail
G=/root/zf/guestopt
TAG=$1; B=$2; REPS=$3; shift 3
mkdir -p $G/out/prove $G/elf/stripped
export CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0 LAMBDA_VM_CARDS=0 CUDA_CACHE_PATH=$G/cuda-cache
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU BUSY"; exit 3; fi
n=0
for V in "$@"; do
  n=$((n+1))
  E=$G/elf/stripped/$V.elf
  [ -f $E ] || llvm-objcopy --strip-debug $G/elf/$V.elf $E
  L=$G/out/prove/$TAG-$V.list; : > $L
  IN=$G/inputs; case $V in cdict*|cboth*) IN=$G/inputs-strip;; esac
  for i in $(seq $REPS); do echo $IN/input_$B.bin >> $L; done
  O=$G/out/prove/$TAG-$n-$V; rm -rf $O; mkdir -p $O
  $G/cli-live prove $E --inputs $L --output-dir $O --time --compression 4 > $O/log.txt 2>&1
  rc=$?
  T=$(grep "BLOCK SERIES [0-9]*/" $O/log.txt | sed -e 's/.*levels \([0-9.]*\)s.*/\1/' | tr '\n' ' ')
  C=$(grep -m1 "BLOCK SERIES 1/" $O/log.txt | sed -e 's/.*cycles \([0-9]*\).*/\1/')
  echo "$n $V $B rc=$rc cycles=$C levels: $T temp=$(nvidia-smi --query-gpu=temperature.gpu,clocks.gr --format=csv,noheader | tr -d ' ')" | tee -a $G/out/prove/$TAG.log
done
echo "ALT DONE $TAG" | tee -a $G/out/prove/$TAG.log
