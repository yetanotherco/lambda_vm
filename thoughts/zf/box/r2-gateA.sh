#!/bin/bash
# Route-2 gate A (piece 5): the slot packer (S) against today's packer (C) on n21, one card.
# S = zf/route2-proto @ SLOT, C = zf/route2-proto-control @ CTL (same head, ROUTE2_SLOT_GROUPS off, FFD bins).
# 3 named blocks x 2 reps alternating (rep 1 C S, rep 2 S C), every proof verified.
# Usage: bash r2-gateA.sh <SLOT sha> <CTL sha>
set -euo pipefail
SLOT=$1; CTL=$2
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
R=/root/zf/r2-gateA; OUT=$R/${RUN:-run}; mkdir -p $OUT
say() { echo "R2GA $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
# The whole script, builds included, runs under the n21 timing lock.
exec 8>/root/zf/n21-timing.lock
flock -w 1800 8 || { echo "VERDICT: R2GA LOCK TIMEOUT"; exit 9; }
gpu_idle || { echo "VERDICT: R2GA GPU BUSY"; exit 9; }
REPO=/root/zf/runc-canonbins/wt
git -C $REPO fetch -q origin zf/route2-proto zf/route2-proto-control
build() { # arm sha
  local arm=$1 sha=$2 wt=$R/wt-$1
  [ -d $wt ] || git -C $REPO worktree add -q --detach $wt $sha
  git -C $wt checkout -q --detach $sha
  [ "$(git -C $wt rev-parse HEAD)" = "$sha" ] || { echo "VERDICT: R2GA HEAD MISMATCH $arm"; exit 1; }
  if [ ! -x $OUT/cli-$arm ] || [ "$(cat $OUT/cli-$arm.sha 2>/dev/null)" != "$sha" ]; then
    (cd $wt && nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build-$arm.log 2>&1) || { tail -30 $OUT/build-$arm.log; echo "VERDICT: R2GA BUILD FAILED $arm"; exit 1; }
    if grep -aq 'empty cubin stubs' $OUT/build-$arm.log; then echo "VERDICT: R2GA STUB CUBINS"; exit 1; fi
    cp $wt/target/release/cli $OUT/cli-$arm; echo $sha > $OUT/cli-$arm.sha
  fi
}
build S $SLOT
build C $CTL
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
sha256sum $OUT/cli-S $OUT/cli-C $E | sed 's/^/SHA /' | tee -a $OUT/summary.log
wait_idle() { for i in $(seq 1 40); do gpu_idle && return 0; sleep 15; done; say "GPU busy"; echo "VERDICT: R2GA GPU BUSY"; exit 9; }
host() { grep -acE 'BATCHED ARGUE TREE ON THE HOST' $1 || true; }
paths() { grep -ah 'BLOCK HOST PATHS' $1 | tail -1 | tr -s ' ' || true; }
fails=0
for rep in 1 2; do
  for b in 25475471 25481021 26427147; do
    if [ $rep = 1 ]; then arms="C S"; else arms="S C"; fi
    for arm in $arms; do
      wait_idle
      L=$OUT/$b.$arm.$rep
      # card memory sampled every 100 ms during the prove
      for try in 1 2; do
        wait_idle
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $L.gpumem 2>/dev/null & SMI=$!
        # foreign provers or compute apps seen during this prove (ours is one app)
        ( while sleep 0.5; do echo "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) $(pgrep -fc 'cli.* prove ' || true)"; done ) > $L.others 2>/dev/null & SMP=$!
        rc=0; /usr/bin/time -v $OUT/cli-$arm prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
        kill $SMI $SMP 2>/dev/null || true; wait $SMI $SMP 2>/dev/null || true
        apps=$(awk 'BEGIN{m=0}{if($1>m)m=$1}END{print m}' $L.others); provers=$(awk 'BEGIN{m=0}{if($2>m)m=$2}END{print m}' $L.others)
        if [ "$apps" -le 1 ] && [ "$provers" -le 2 ]; then break; fi
        say "CONTAMINATED $b $arm rep$rep try$try apps=$apps provers=$provers (rerun once)"
      done
      vrc=0; $OUT/cli-$arm verify $L.proof $E --time > $L.verify.log 2>&1 || vrc=$?
      raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
      ph=$(grep -h '^BLOCK PHASES:' $L.log | tail -1 | sed -E 's/.* A ([0-9.]+) · B ([0-9.]+).*/A=\1 B=\2/' || true)
      l1=$(grep -h '^BLOCK LEVEL 1:' $L.log | sed -E 's/.*prove ([0-9.]+) · end ([0-9.]+)/L1prove=\1 L1end=\2/' || true)
      rows=$(grep -h '^BLOCK LEVEL [0-9] ROWS:' $L.log | sed -E 's/BLOCK LEVEL ([0-9]+) ROWS: ([0-9]+) .*padded rows ([0-9]+).*/L\1=\2,\3/' | tr '\n' ' ' || true)
      bb=$(grep -h '^BLOCK BASE BYTES' $L.log | sed -E 's/BLOCK BASE BYTES: ([0-9]+) .*/\1/' || true)
      ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
      rss=$(grep -h 'Maximum resident set size' $L.log | awk '{print $NF}')
      gmax=$(sort -n $L.gpumem | tail -1)
      slot=$(grep -ah 'ROUTE2 SLOT PACKER: flush' $L.log | sed -E 's/^ROUTE2 SLOT PACKER: //' || true)
      pk=$(grep -ah 'BLOCK PACKER GROUPS' $L.log | sed -E 's/^BLOCK PACKER GROUPS: //' | tail -1 || true)
      early=$(grep -ah 'BLOCK EARLY STATEMENT' $L.log | sed -E 's/.*lead ([0-9.]+)s · ([^·]*) ·.*/early_lead=\1 \2/' || true)
      [ "$rc" = 0 ] && [ "$vrc" = 0 ] && [ "$ver" -ge 1 ] || fails=$((fails+1))
      say "ROW $b $arm rep$rep rc=$rc vrc=$vrc verified=$ver total=$raw $ph $l1 rows=[$rows] base_bytes=$bb host_trees=$(host $L.log) paths=[$(paths $L.log)] host_rss_kb=$rss gpu_max_mib=$gmax [$pk] [$early] [$slot]"
      say "PHASEB $b $arm rep$rep classes=$(grep -ah 'ROUTE2 GROUP CLASSES' $L.log | sed -E 's/^ROUTE2 GROUP CLASSES: //' | tail -1) groups=$(grep -ah 'BLOCK PHASE-B GROUPS' $L.log | sed -E 's/^[^)]*\): //' | tail -1)"
    done
  done
done
echo "VERDICT: R2GA DONE fails=$fails (read the ROW lines: pass = S total <= C + 0.10 s on each block, host_trees 0, all verified)" | tee -a $OUT/summary.log
