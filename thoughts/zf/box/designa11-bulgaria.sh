#!/bin/bash
# Design A11 on Bulgaria (TR 7960X, 2x 5090, the live 2x class): ABAB of the A11 defaults (share 72) vs
# + parallel compile (ZF_A10_PCOMPILE=1), 3 named + 3 fresh blocks, first visits (each block once per process).
# One prover process PAIR PER BLOCK AND ARM (coordinator card 0, worker card 1): two design-A processes on a
# 120 GiB host were OOM-killed after 4 blocks in one series (12-18 21:00Z). Arm order alternates per block. Runs only while the cards are idle (the live
# stream paused by the lead). No build here: cli c7bef5ac2 copied in (sha256 927facdc83ac...).
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root
export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/local/cuda/lib64
T=$(nproc)
export CUDA_DEVICE_ORDER=PCI_BUS_ID RAYON_NUM_THREADS=${RAYON:-$((T / 2))}
unset CUDA_VISIBLE_DEVICES LAMBDA_VM_CARDS || true
W=/root/zf/designA11; CLI=$W/cli-c7bef5ac2; ELF=$W/in/ethrex_gp2.elf
[ "$(sha256sum $CLI | cut -c1-12)" = 927facdc83ac ] || { echo "VERDICT: cli sha mismatch"; exit 8; }
BLOCKS=${BLOCKS:-25475471 25481021 26427147 26654460 26655127 26656114}
O=$W/${TAG:-bg}; mkdir -p $O
idle() {
  local used apps; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "VERDICT: GPU-BUSY used=$used apps=$apps"; exit 9; fi
}
evict() { for f in $(for b in $BLOCKS; do echo $W/in/input_$b.bin; done) $CLI; do python3 -I -c 'import os,sys; fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)' "$f"; done; sync; }
TLB="ZF_A7_TWOLEAF=1 ZF_A6_L3TAIL=1 ZF_A7_LEFT_PCT=72 ZF_A10_XSTORE=1 ZF_A10_VALIDATE=beside ZF_A10_LAZYCUT=1"
arm() { # $1 tag, $2 extra env words, $3 block
  local m=$1 d=$O/$1_$3; local BLOCKS=$3; rm -rf $d; mkdir -p $d/proofs
  local envs=(); read -r -a envs <<< "$TLB $2"
  idle; evict
  printf 'coordinator 127.0.0.1:46522\nworker 127.0.0.1:46523 1 %s\nwindows auto\ndeadlines-ms 120000 240000 240000\nnext-attempt-ms 600000\n' "$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')" > $d/topology
  for b in $BLOCKS; do echo $W/in/input_$b.bin; done > $d/list
  env "${envs[@]}" $CLI worker $d/topology 0 --guest $ELF > $d/worker.log 2>&1 & local wk=$!
  sleep 3
  local rc=0
  env "${envs[@]}" CUDA_VISIBLE_DEVICES=0 LAMBDA_VM_CARDS=0 $CLI prove $ELF --inputs $d/list --topology $d/topology --output-dir $d/proofs --compression 4 --fixed=require > $d/coord.log 2>&1 || rc=$?
  sleep 2; kill $wk 2>/dev/null || true; wait $wk 2>/dev/null || true
  grep -a -E "^BLOCK SERIES [0-9]" $d/coord.log | sed -E "s/^/$m: /; s/ · rss.*//" | cut -c1-200 || true
  echo "ARM $m rc=$rc"
}
echo "START $(date -u +%T) threads $T rayon $RAYON_NUM_THREADS"
idle
i=0
for b in ${ALL:-25475471 25481021 26427147 26654460 26655127 26656114}; do
  if [ $((i % 2)) -eq 0 ]; then arm d72 "" $b; arm pc "ZF_A10_PCOMPILE=1" $b; else arm pc "ZF_A10_PCOMPILE=1" $b; arm d72 "" $b; fi
  i=$((i + 1))
done
for a in d72 pc; do
  echo "$a sum: $(cat $O/${a}_*/coord.log | grep -a -o '^BLOCK SERIES 1/1: [^ ]* · levels [0-9.]*' | awk '{s+=$NF; n++} END{printf "%.2f over %d", s, n}') | leaf-1 compile median: $(cat $O/${a}_*/coord.log | grep -a -o 'A10 TIMES leaf 1: walk [0-9.]* s compile [0-9.]*' | awk '{print $NF}' | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)], NR}') | worker leaf-0: $(cat $O/${a}_*/worker.log | grep -a -o 'A10 TIMES leaf 0: walk [0-9.]* s compile [0-9.]*' | awk '{print $NF}' | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)], NR}')"
done
echo "VERDICT: designA11 bulgaria done $(date -u +%T)"
