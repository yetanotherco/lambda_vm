#!/bin/bash
# prove.sh <tag> <block> <reps> <variant>... : for each variant, one process proving <block> reps times
# (series mode, compression 4, one card, as the live one-machine run). Appends BLOCK SERIES lines to out/prove/<tag>.log
set -uo pipefail
G=/root/zf/guestopt
TAG=$1; B=$2; REPS=$3; shift 3
mkdir -p $G/out/prove $G/elf/stripped
export CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0 LAMBDA_VM_CARDS=0 CUDA_CACHE_PATH=$G/cuda-cache
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU BUSY"; exit 3; fi
for V in "$@"; do
  E=$G/elf/stripped/$V.elf
  [ -f $E ] || llvm-objcopy --strip-debug $G/elf/$V.elf $E
  L=$G/out/prove/$TAG-$V.list; : > $L
  for i in $(seq $REPS); do echo $G/inputs/input_$B.bin >> $L; done
  O=$G/out/prove/$TAG-$V-$(date -u +%H%M%S); mkdir -p $O
  $G/cli-live prove $E --inputs $L --output-dir $O --time --compression 4 > $O/log.txt 2>&1
  rc=$?
  grep "BLOCK SERIES" $O/log.txt | sed -e "s/^/$V $B /" | tee -a $G/out/prove/$TAG.log
  echo "$V $B rc=$rc" | tee -a $G/out/prove/$TAG.log
  ls $O/*.proof 2>/dev/null | head -1 > $O/first-proof.txt
done
