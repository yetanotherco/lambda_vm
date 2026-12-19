#!/bin/bash
# Design A13 on Bulgaria (TR 7960X, 2x 5090, the live 2x class): like-for-like RESIDENT series, first visits.
# Each arm = one process pair proving the 6 blocks in a row (coordinator card 0, worker card 1); order
# ordinary, design A (cli $SHA: A13 defaults = A12 + store groups stamped at once + parts executed at once; cut share $PCT), ordinary, design A.
# Runs only while the cards are idle (the live stream paused by the lead). No build here.
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root
export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/local/cuda/lib64
T=$(nproc)
export CUDA_DEVICE_ORDER=PCI_BUS_ID RAYON_NUM_THREADS=${RAYON:-$((T / 2))}
unset CUDA_VISIBLE_DEVICES LAMBDA_VM_CARDS || true
W=/root/zf/designA13; CLI=$W/cli-${SHA:?}; ELF=/root/zf/designA11/in/ethrex_gp2.elf
[ "$(sha256sum $CLI | cut -c1-12)" = "${CLI_SHA256:?}" ] || { echo "VERDICT: cli sha mismatch"; exit 8; }
BLOCKS=${BLOCKS:-25475471 25481021 26427147 26654460 26655127 26656114}
O=$W/${TAG:-res}; mkdir -p $O
idle() {
  local used apps; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "VERDICT: GPU-BUSY used=$used apps=$apps"; exit 9; fi
}
evict() { for f in $(for b in $BLOCKS; do echo /root/zf/designA11/in/input_$b.bin; done) $CLI; do python3 -I -c 'import os,sys; fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)' "$f"; done; sync; }
TLB="ZF_A7_TWOLEAF=1 ZF_A6_L3TAIL=1 ZF_A7_LEFT_PCT=${PCT:-66} ZF_A10_XSTORE=1 ZF_A10_VALIDATE=beside ZF_A10_LAZYCUT=1"
arm() { # $1 tag, $2 fixed word or none, $3 env words
  local m=$1 d=$O/$1; rm -rf $d; mkdir -p $d/proofs
  local envs=(); read -r -a envs <<< "ZF_A11_NONE=1 $3"
  local cargs=(); [ "$2" != none ] && cargs=("--fixed=$2")
  idle; evict
  printf 'coordinator 127.0.0.1:46522\nworker 127.0.0.1:46523 1 %s\nwindows auto\ndeadlines-ms 120000 240000 240000\nnext-attempt-ms 600000\n' "$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')" > $d/topology
  for b in $BLOCKS; do echo /root/zf/designA11/in/input_$b.bin; done > $d/list
  env "${envs[@]}" $CLI worker $d/topology 0 --guest $ELF > $d/worker.log 2>&1 & local wk=$!
  sleep 3
  local rc=0 peakw=0
  ( while kill -0 $wk 2>/dev/null; do r=$(awk '/VmRSS/{print $2}' /proc/$wk/status 2>/dev/null || echo 0); echo $r; sleep 1; done ) > $d/worker-rss.txt &
  local smp=$!
  env "${envs[@]}" CUDA_VISIBLE_DEVICES=0 LAMBDA_VM_CARDS=0 $CLI prove $ELF --inputs $d/list --topology $d/topology --output-dir $d/proofs --compression 4 "${cargs[@]}" > $d/coord.log 2>&1 || rc=$?
  sleep 2; kill $wk 2>/dev/null || true; wait $wk 2>/dev/null || true; wait $smp 2>/dev/null || true
  grep -a -E "^BLOCK SERIES [0-9]" $d/coord.log | sed -E "s/^/$m: /; s/ · wall.*peak ([0-9.]+) GiB.*/ · coord peak \1 GiB/" | cut -c1-200 || true
  echo "ARM $m rc=$rc worker peak $(sort -n $d/worker-rss.txt | tail -1 | awk '{printf "%.1f GiB", $1/1048576}')"
}
echo "START $(date -u +%T) threads $T rayon $RAYON_NUM_THREADS"
idle
# ARMS (default "ordinary designA ordinary2 designA2"): an arm named ordinary* proves without --fixed; any other is
# design A at share ARMPCT_<arm> (default PCT) with extra words ARMENV_<arm>.
ARMS=${ARMS:-ordinary designA ordinary2 designA2}
for a in $ARMS; do
  case $a in
    ordinary*) arm $a none "";;
    *) p=ARMPCT_$a; e=ARMENV_$a; arm $a require "$TLB ZF_A7_LEFT_PCT=${!p:-${PCT:-66}} ${!e:-}";;
  esac
done
for a in $ARMS; do
  echo "$a sum: $(grep -a -o '^BLOCK SERIES [0-9]*/6: [^ ]* · levels [0-9.]*' $O/$a/coord.log | awk '{s+=$NF; n++} END{printf "%.2f over %d", s, n}')"
done
echo "VERDICT: designA13 bulgaria resident done $(date -u +%T)"
