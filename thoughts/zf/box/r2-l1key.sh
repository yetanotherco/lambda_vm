#!/bin/bash
# Route-2 L1 key sanity (kinds step 1): level 1 at BALU/XALU/LANES 2^20 + split remainders + lean tail
# 2^16. The 3 named blocks prove and verify once each under the n21 timing lock; report each level's
# padded rows and tables, host-built argue trees and the early statement.
# Pre-registered PASS: rc 0, verified, host_trees 0, early statement match on all three; L1 padded rows
# / tables = the laptop's (T1 rows at production cuts): 12.421 M / 30, 23.570 M / 40, 19.737 M / 38;
# L2 padded 2.106 / 4.028 / 3.337 M (to the printed 0.001 M).
# Usage: bash r2-l1key.sh <EXPECT_HEAD>
set -euo pipefail
EXPECT_HEAD=$1
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
WT=/root/zf/r2-admission-wt
OUT=/root/zf/r2-l1key/$EXPECT_HEAD; mkdir -p $OUT
say() { echo "R2L1 $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
exec 8>/root/zf/n21-timing.lock
flock -w 1800 8 || { echo "VERDICT: R2L1 LOCK TIMEOUT"; exit 9; }
gpu_idle || { echo "VERDICT: R2L1 GPU BUSY"; exit 9; }
git -C $WT fetch -q origin zf/route2-proto
git -C $WT checkout -q --detach $EXPECT_HEAD
[ "$(git -C $WT rev-parse HEAD)" = "$EXPECT_HEAD" ] || { echo "VERDICT: R2L1 HEAD MISMATCH"; exit 3; }
(cd $WT && nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build.log 2>&1) || { tail -30 $OUT/build.log; echo "VERDICT: R2L1 BUILD FAILED"; exit 1; }
if grep -aq 'empty cubin stubs' $OUT/build.log; then echo "VERDICT: R2L1 STUB CUBINS"; exit 1; fi
cp $WT/target/release/cli $OUT/cli
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
sha256sum $OUT/cli $E | sed 's/^/SHA /' | tee -a $OUT/summary.log
declare -A WANT=([25475471]="12.421 30 2.106" [25481021]="23.570 40 4.028" [26427147]="19.737 38 3.337")
fails=0
for b in 25475471 25481021 26427147; do
  gpu_idle || { sleep 20; gpu_idle || { echo "VERDICT: R2L1 GPU BUSY"; exit 9; }; }
  L=$OUT/$b
  rc=0; /usr/bin/time -v $OUT/cli prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
  vrc=0; $OUT/cli verify $L.proof $E --time > $L.verify.log 2>&1 || vrc=$?
  ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
  raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
  early=$(grep -ah 'BLOCK EARLY STATEMENT' $L.log | tail -1 || true)
  host=$(grep -acE 'BATCHED ARGUE TREE ON THE HOST' $L.log || true)
  l1=$(grep -h '^BLOCK LEVEL 1 ROWS:' $L.log | tail -1 | sed -nE 's/.*padded rows ([0-9]+) over ([0-9]+) tables.*/\1 \2/p')
  l2=$(grep -h '^BLOCK LEVEL 2 ROWS:' $L.log | tail -1 | sed -nE 's/.*padded rows ([0-9]+) over ([0-9]+) tables.*/\1 \2/p')
  got="$(awk -v r="${l1% *}" 'BEGIN{printf "%.3f", r/1e6}') ${l1#* } $(awk -v r="${l2% *}" 'BEGIN{printf "%.3f", r/1e6}')"
  ok=1
  [ "$rc" = 0 ] && [ "$vrc" = 0 ] && [ "$ver" -ge 1 ] && [ "$host" = 0 ] || ok=0
  echo "$early" | grep -q 'statement and roots match' || ok=0
  [ "$got" = "${WANT[$b]}" ] || ok=0
  [ $ok = 1 ] || fails=$((fails+1))
  say "ROW $b rc=$rc vrc=$vrc verified=$ver total=$raw host_trees=$host L1/L2 got [$got] want [${WANT[$b]}] (L1 raw $l1, L2 raw $l2) [$early] -> $([ $ok = 1 ] && echo ok || echo MISS)"
done
echo "VERDICT: R2L1 $([ $fails -eq 0 ] && echo PASS || echo "FAIL ($fails)")" | tee -a $OUT/summary.log
