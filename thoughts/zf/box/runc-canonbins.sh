#!/bin/bash
# Run C: canonical (size-independent) argue bin order. One binary, arms by env word read once:
#   A = default (first-fit-decreasing by cells), C = LAMBDA_VM_ARGUE_BIN_ORDER=canon (table order, first-fit),
#   N = LAMBDA_VM_ARGUE_BIN_ORDER=next (table order, next-fit). Same 2^26 cap in all arms.
# n21, one card. Usage: bash runc-canonbins.sh <EXPECT_HEAD>   (from /root/zf/runc-canonbins/wt)
set -uo pipefail
EXPECT_HEAD=$1
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
OUT=/root/zf/runc-canonbins/run; mkdir -p $OUT
say() { echo "RUNC $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
head=$(git rev-parse --short=9 HEAD)
[ "$head" = "$EXPECT_HEAD" ] || { echo "VERDICT: RUNC HEAD MISMATCH $head"; exit 1; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
if [ ! -x $OUT/cli ]; then
  gpu_idle || { echo "VERDICT: RUNC GPU BUSY"; exit 9; }
  nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build.log 2>&1 || { tail -30 $OUT/build.log; echo "VERDICT: RUNC BUILD FAILED"; exit 1; }
  if grep -aq 'empty cubin stubs' $OUT/build.log; then echo "VERDICT: RUNC STUB CUBINS"; exit 1; fi
  cp target/release/cli $OUT/cli
fi
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
sha256sum $OUT/cli $E | sed 's/^/SHA /' | tee -a $OUT/summary.log
exec 8>/root/zf/n21-timing.lock
flock -w 1800 8 || { echo "VERDICT: RUNC LOCK TIMEOUT"; exit 9; }
wait_idle() { for i in $(seq 1 40); do gpu_idle && return 0; sleep 15; done; say "GPU busy"; echo "VERDICT: RUNC GPU BUSY"; exit 9; }
envof() { case $1 in A) echo "";; C) echo canon;; N) echo next;; esac; }
host() { grep -acE 'BATCHED ARGUE TREE ON THE HOST' $1 || true; }
paths() { grep -ah 'BLOCK HOST PATHS' $1 | tail -1 | tr -s ' ' || true; }
ARMS=${ARMS:-"A C N"}
for rep in 1 2; do
  for b in 25475471 25481021 26427147; do
    if [ $rep = 1 ]; then arms="$ARMS"; else arms=$(echo $ARMS | tr ' ' '\n' | tac | tr '\n' ' '); fi
    for arm in $arms; do
      wait_idle
      L=$OUT/$b.$arm.$rep
      ev=$(envof $arm)
      rc=0; env ${ev:+LAMBDA_VM_ARGUE_BIN_ORDER=$ev} $OUT/cli prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
      vrc=0; env ${ev:+LAMBDA_VM_ARGUE_BIN_ORDER=$ev} $OUT/cli verify $L.proof $E --time > $L.verify.log 2>&1 || vrc=$?
      raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
      ph=$(grep -h '^BLOCK PHASES:' $L.log | tail -1 | sed -E 's/.* A ([0-9.]+) · B ([0-9.]+).*/A=\1 B=\2/')
      l1=$(grep -h '^BLOCK LEVEL 1:' $L.log | sed -E 's/.*prove ([0-9.]+) · end ([0-9.]+)/L1prove=\1 L1end=\2/')
      l2=$(grep -h '^BLOCK LEVEL 2:' $L.log | sed -E 's/.*prove ([0-9.]+) · end ([0-9.]+)/L2prove=\1/')
      rows=$(grep -h 'ROWS:' $L.log | sed -E 's/BLOCK LEVEL ([0-9]+) ROWS: ([0-9]+) .*padded rows ([0-9]+).*/L\1=\2,\3/' | tr '\n' ' ')
      bb=$(grep -h '^BLOCK BASE BYTES' $L.log | sed -E 's/BLOCK BASE BYTES: ([0-9]+) .*/\1/')
      ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
      ord=$(grep -ac 'RUNC ARGUE BIN ORDER' $L.log || true)
      say "ROW $b $arm rep$rep rc=$rc vrc=$vrc verified=$ver order_lines=$ord total=$raw $ph $l1 $l2 rows=[$rows] base_bytes=$bb host_trees=$(host $L.log) paths=[$(paths $L.log)]"
    done
  done
done
for b in 25475471 25481021 26427147; do
  for arm in $ARMS; do
    wait_idle
    L=$OUT/$b.$arm.diag
    ev=$(envof $arm); env ${ev:+LAMBDA_VM_ARGUE_BIN_ORDER=$ev} LAMBDA_VM_BASE_SPLIT=1 $OUT/cli prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || say "DIAG $b $arm rc=$?"
    bins=$(grep -ahoE 'handed back [0-9]+ trees in [0-9]+ bins' $L.log | awk '{t+=$3; n+=$6; g++} END {print "groups="g" trees="t" bins="n}')
    say "DIAG $b $arm $bins host_trees=$(host $L.log)"
  done
done
echo "VERDICT: RUNC DONE (read the ROW and DIAG lines)" | tee -a $OUT/summary.log
