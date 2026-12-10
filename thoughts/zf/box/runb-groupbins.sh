#!/bin/bash
# Run B (D-FASTVERIFY-NEXT-fable experiment 2): default argue bins (cap 2^26) vs one bin a group (cap 2^30).
# Arm A = Run A's cli.A (27738031d: origin/main + row/bytes prints), arm C = this branch (+ BlockFormat::DEFAULT cap 30).
# n21, one card. Usage: bash runb-groupbins.sh <EXPECT_HEAD>   (from /root/zf/runb-groupbins/wt)
set -euo pipefail
EXPECT_HEAD=$1
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
OUT=/root/zf/runb-groupbins/run; mkdir -p $OUT
say() { echo "RUNB $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
head=$(git rev-parse --short=9 HEAD)
[ "$head" = "$EXPECT_HEAD" ] || { echo "VERDICT: RUNB HEAD MISMATCH $head"; exit 1; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
cp /root/zf/runa-bins/rows/cli.A $OUT/cli.A
if [ ! -x $OUT/cli.C ]; then
  nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build.C.log 2>&1 || { tail -30 $OUT/build.C.log; echo "VERDICT: RUNB BUILD FAILED"; exit 1; }
  if grep -aq 'empty cubin stubs' $OUT/build.C.log; then echo "VERDICT: RUNB STUB CUBINS"; exit 1; fi
  cp target/release/cli $OUT/cli.C
fi
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
sha256sum $OUT/cli.A $OUT/cli.C $E | sed 's/^/SHA /' | tee -a $OUT/summary.log
exec 8>/root/zf/n21-timing.lock
flock -w 1800 8 || { echo "VERDICT: RUNB LOCK TIMEOUT"; exit 9; }
wait_idle() { for i in $(seq 1 40); do gpu_idle && return 0; sleep 15; done; say "GPU busy"; echo "VERDICT: RUNB GPU BUSY"; exit 9; }
fallback() { grep -aciE 'fall(s|ing)? back|fallback|out of (card|device) memory|refused|on the host [1-9]' $1 || true; }
for rep in 1 2; do
  for b in 25475471 25481021 26427147; do
    if [ $rep = 1 ]; then arms="A C"; else arms="C A"; fi
    for arm in $arms; do
      wait_idle
      L=$OUT/$b.$arm.$rep
      rc=0; $OUT/cli.$arm prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
      vrc=0; $OUT/cli.$arm verify $L.proof $E --time > $L.verify.log 2>&1 || vrc=$?
      raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
      ph=$(grep -h '^BLOCK PHASES:' $L.log | tail -1 | sed -E 's/.* A ([0-9.]+) · B ([0-9.]+).*/A=\1 B=\2/')
      l1=$(grep -h '^BLOCK LEVEL 1:' $L.log | sed -E 's/.*prove ([0-9.]+) · end ([0-9.]+)/L1prove=\1 L1end=\2/')
      l2=$(grep -h '^BLOCK LEVEL 2:' $L.log | sed -E 's/.*prove ([0-9.]+) · end ([0-9.]+)/L2prove=\1/')
      rows=$(grep -h 'ROWS:' $L.log | sed -E 's/BLOCK LEVEL ([0-9]+) ROWS: ([0-9]+) .*padded rows ([0-9]+).*/L\1=\2,\3/' | tr '\n' ' ')
      bb=$(grep -h '^BLOCK BASE BYTES' $L.log | sed -E 's/BLOCK BASE BYTES: ([0-9]+) .*/\1/')
      fb=$(grep -h 'Block proof written' $L.log | sed -E 's/.*\(([0-9]+) bytes\).*/\1/')
      ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
      say "ROW $b $arm rep$rep rc=$rc vrc=$vrc verified=$ver total=$raw $ph $l1 $l2 rows=[$rows] base_bytes=$bb file_bytes=$fb fallback_lines=$(fallback $L.log)"
    done
  done
done
# Untimed diagnostic pass: bins and trees built on the host, per group argue.
for b in 25475471 25481021 26427147; do
  for arm in A C; do
    wait_idle
    L=$OUT/$b.$arm.diag
    LAMBDA_VM_BASE_SPLIT=1 $OUT/cli.$arm prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || say "DIAG $b $arm rc=$?"
    bins=$(grep -ahoE 'handed back [0-9]+ trees in [0-9]+ bins' $L.log | awk '{t+=$3; n+=$6; g++} END {print "groups="g" trees="t" bins="n}')
    host=$(grep -ahoE 'on the host [0-9]+' $L.log | awk '{h+=$4} END {print "host_trees="h+0}')
    say "DIAG $b $arm $bins $host fallback_lines=$(fallback $L.log)"
  done
done
echo "VERDICT: RUNB DONE (read the ROW and DIAG lines)" | tee -a $OUT/summary.log
