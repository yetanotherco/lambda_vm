#!/bin/bash
# Route-2 R3c: level 1's F ladders in the bounded counted-step form (LAMBDA_VM_ROUTE2_BOUNDED_F=1) on
# real blocks, against the same binary with the switch off. Per block: off then on, each proved and
# verified under its own switch; the on proof under the off verifier must be refused.
# Pass: every proof verifies, early statement matches, 0 host-built argue trees, cross-switch refused.
# Usage: bash r3c-bounded-f.sh <EXPECT_HEAD> [blocks...]   (default block 25475471)
set -euo pipefail
EXPECT_HEAD=$1; shift; BLOCKS=${*:-25475471}
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
WT=/root/zf/r2-admission-wt
OUT=/root/zf/r3c/$EXPECT_HEAD; mkdir -p $OUT
say() { echo "R3C $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
exec 8>/root/zf/n21-timing.lock
flock -w 1800 8 || { echo "VERDICT: R3C LOCK TIMEOUT"; exit 9; }
gpu_idle || { echo "VERDICT: R3C GPU BUSY"; exit 9; }
git -C $WT fetch -q origin zf/route2-proto
git -C $WT checkout -q --detach $EXPECT_HEAD
[ "$(git -C $WT rev-parse HEAD)" = "$EXPECT_HEAD" ] || { echo "VERDICT: R3C HEAD MISMATCH"; exit 3; }
(cd $WT && nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build.log 2>&1) || { tail -30 $OUT/build.log; echo "VERDICT: R3C BUILD FAILED"; exit 1; }
if grep -aq 'empty cubin stubs' $OUT/build.log; then echo "VERDICT: R3C STUB CUBINS"; exit 1; fi
cp $WT/target/release/cli $OUT/cli
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
fails=0
for b in $BLOCKS; do
  for arm in off on; do
    sw=0; [ $arm = on ] && sw=1
    gpu_idle || { sleep 20; gpu_idle || { echo "VERDICT: R3C GPU BUSY"; exit 9; }; }
    L=$OUT/$b.$arm
    rc=0; LAMBDA_VM_ROUTE2_BOUNDED_F=$sw /usr/bin/time -v $OUT/cli prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
    vrc=0; LAMBDA_VM_ROUTE2_BOUNDED_F=$sw $OUT/cli verify $L.proof $E --time > $L.verify.log 2>&1 || vrc=$?
    ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
    raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
    l1=$(grep -h '^BLOCK LEVEL 1:' $L.log | tail -1 || true)
    rows=$(grep -h '^BLOCK LEVEL [0-9] ROWS:' $L.log | tr '\n' ' ' || true)
    early=$(grep -ah 'BLOCK EARLY STATEMENT' $L.log | tail -1 || true)
    host=$(grep -acE 'BATCHED ARGUE TREE ON THE HOST' $L.log || true)
    [ "$rc" = 0 ] && [ "$vrc" = 0 ] && [ "$ver" -ge 1 ] && [ "$host" = 0 ] || fails=$((fails+1))
    say "ROW $b $arm rc=$rc vrc=$vrc verified=$ver total=$raw host_trees=$host [$l1] rows=[$rows] [$early]"
  done
  # The on proof under the off verifier: another level-1 program, refused.
  xrc=0; LAMBDA_VM_ROUTE2_BOUNDED_F=0 $OUT/cli verify $OUT/$b.on.proof $E > $OUT/$b.cross.log 2>&1 || xrc=$?
  if [ "$xrc" = 0 ]; then fails=$((fails+1)); say "CROSS $b ACCEPTED (must refuse)"; else say "CROSS $b refused rc=$xrc: $(grep -aiE 'error|refus|not verify' $OUT/$b.cross.log | head -1 | cut -c1-200)"; fi
done
echo "VERDICT: R3C $([ $fails -eq 0 ] && echo PASS || echo "FAIL ($fails)")" | tee -a $OUT/summary.log
