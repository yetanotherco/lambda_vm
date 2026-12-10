#!/bin/bash
# zc-grid-compiled on n21 (one card): the CPU table's grid pass (rounds 0/1) compiled with nvcc,
# everything else interpreted. C = origin/main 0dfdc34d3, G = zf/zc-grid-compiled <sha>.
# Phase 1 (identity): G with LAMBDA_VM_ZC_GRID_XCHECK=1 on 25475471 + 25481021: every compiled launch
#   also runs the interpreter, sums + violation compared limb for limb; proofs verified.
# Phase 2 (A/B): 3 named blocks x 2 reps alternating (rep 1 C G, rep 2 G C), every proof verified,
#   proofs compared byte for byte.
# Gate (pre-registered): mismatches 0; G <= C - 0.15 s on the median block (26427147) AND
#   G <= C - 0.25 s on the large block (25481021), mean of the 2 reps, whole-proof time.
# Usage: bash zcg-ab.sh <G sha>
set -euo pipefail
G_SHA=$1
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
OUT=/root/zf/zcg/ab-${G_SHA:0:9}; mkdir -p $OUT
say() { echo "ZCG $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
# The whole script (builds included) holds the shared n21 timing lock.
exec 8>/root/zf/n21-timing.lock
flock -w 3600 8 || { echo "VERDICT: LOCK TIMEOUT"; exit 9; }
say "lock held"
REPO=/root/zf/runc-canonbins/wt
git -C $REPO fetch -q origin zf/zc-grid-compiled main
C_SHA=$(git -C $REPO rev-parse 0dfdc34d3)
build() { # arm sha
  local arm=$1 sha=$2 wt=/root/zf/zcg/wt-$1
  [ -d $wt ] || git -C $REPO worktree add -q --detach $wt $sha
  git -C $wt checkout -q --detach $sha
  [ "$(git -C $wt rev-parse HEAD)" = "$sha" ] || { echo "VERDICT: ZCG HEAD MISMATCH $arm"; exit 1; }
  if [ ! -x $OUT/cli-$arm ]; then
    local t0=$(date +%s)
    (cd $wt && nice -n 5 cargo build --release -p cli --features cuda -j 24 -vv > $OUT/build-$arm.log 2>&1) || { tail -30 $OUT/build-$arm.log; echo "VERDICT: ZCG BUILD FAILED $arm"; exit 1; }
    say "BUILD $arm wall=$(( $(date +%s) - t0 ))s"
    if grep -aq 'empty cubin stubs' $OUT/build-$arm.log; then echo "VERDICT: ZCG STUB CUBINS"; exit 1; fi
    cp $wt/target/release/cli $OUT/cli-$arm
  fi
}
# Reuse the main binary another lane built at the same sha when present.
PREV=$(ls -t /root/zf/zcs/ab-*/cli-C 2>/dev/null | head -1 || true)
if [ -n "$PREV" ] && [ ! -x $OUT/cli-C ]; then cp $PREV $OUT/cli-C; say "C reused $PREV"; fi
build G $G_SHA
build C $C_SHA
grep -aE 'sumcheck nvcc|zc_grid_compiled nvcc' $OUT/build-G.log | sed 's/^/  /' | tee -a $OUT/summary.log || true
grep -aE "Compiling entry function 'zc_grid_cpu|Used [0-9]+ registers|bytes stack frame" $OUT/build-G.log | grep -A2 "zc_grid_cpu" | head -12 | sed 's/^/  PTXAS /' | tee -a $OUT/summary.log || true
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
sha256sum $OUT/cli-G $OUT/cli-C $E | sed 's/^/SHA /' | tee -a $OUT/summary.log
wait_idle() { for i in $(seq 1 40); do gpu_idle && return 0; sleep 15; done; echo "VERDICT: ZCG GPU BUSY"; exit 9; }
# Phase 1: identity on real launches.
for b in 25475471 25481021; do
  wait_idle
  L=$OUT/$b.xcheck
  rc=0; LAMBDA_VM_ZC_GRID_XCHECK=1 $OUT/cli-G prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
  vrc=0; $OUT/cli-G verify $L.proof $E > $L.verify.log 2>&1 || vrc=$?
  ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
  n=$(grep -ac '^ZC GRID XCHECK' $L.log || true)
  bad=$(grep -a '^ZC GRID XCHECK' $L.log | grep -c 'same=false' || true)
  first=$(grep -ac '^ZC GRID COMPILED: first session on cpu' $L.log || true)
  parts=$(grep -a '^ZC GRID XCHECK' $L.log | sed -E 's/.*part=([^ ]+) .*/\1/' | sort | uniq -c | tr '\n' ' ')
  say "XCHECK $b rc=$rc vrc=$vrc verified=$ver compiled_first=$first launches=$n mismatches=$bad parts: $parts"
  [ "$rc" = 0 ] && [ "$vrc" = 0 ] && [ "$ver" -ge 1 ] && [ "$n" -gt 0 ] && [ "$bad" = 0 ] || { echo "VERDICT: ZCG XCHECK FAIL $b"; exit 1; }
done
# Phase 2: A/B.
fails=0
for rep in 1 2; do
  for b in 25475471 25481021 26427147; do
    if [ $rep = 1 ]; then arms="C G"; else arms="G C"; fi
    for arm in $arms; do
      wait_idle
      L=$OUT/$b.$arm.$rep
      rc=0; $OUT/cli-$arm prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
      vrc=0; $OUT/cli-$arm verify $L.proof $E > $L.verify.log 2>&1 || vrc=$?
      raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
      ph=$(grep -h '^BLOCK PHASES:' $L.log | tail -1 | sed -E 's/.* A ([0-9.]+) · B ([0-9.]+).*/A=\1 B=\2/' || true)
      zr=$(grep -ahoE 'zc rounds [0-9.]+s' $L.log | awk '{gsub("s","",$3); t+=$3} END {printf "%.3f", t}' || true)
      zs=$(grep -ahoE 'zc setup [0-9.]+s' $L.log | awk '{gsub("s","",$3); t+=$3} END {printf "%.3f", t}' || true)
      ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
      comp=$(grep -ac '^ZC GRID COMPILED' $L.log || true)
      [ "$rc" = 0 ] && [ "$vrc" = 0 ] && [ "$ver" -ge 1 ] || fails=$((fails+1))
      say "ROW $b $arm rep$rep rc=$rc vrc=$vrc verified=$ver total=$raw $ph zc_setup_sum=$zs zc_rounds_sum=$zr compiled=$comp sha=$(sha256sum < $L.proof | cut -c1-16)"
    done
  done
done
for b in 25475471 25481021 26427147; do
  same=$(sha256sum $OUT/$b.[CG].*.proof | awk '{print $1}' | sort -u | wc -l)
  c=$(grep -h "ROW $b C " $OUT/summary.log | sed -E 's/.*total=([0-9.]+).*/\1/' | awk '{t+=$1} END {printf "%.3f", t/NR}')
  g=$(grep -h "ROW $b G " $OUT/summary.log | sed -E 's/.*total=([0-9.]+).*/\1/' | awk '{t+=$1} END {printf "%.3f", t/NR}')
  say "BLOCK $b C_mean=$c G_mean=$g delta=$(echo "$g - $c" | bc -l | cut -c1-7) distinct_proofs=$same"
done
echo "VERDICT: ZCG DONE fails=$fails (gate: 26427147 G <= C - 0.15 s AND 25481021 G <= C - 0.25 s; xcheck mismatches 0)" | tee -a $OUT/summary.log
