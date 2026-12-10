#!/bin/bash
# Route-2 8f' card gate (F only, bounded rows; NOT constant-time verification): one binary at
# EXPECT_HEAD (S1 parity (b) + S2 keyed cuts), control arm C = LAMBDA_VM_ROUTE2_BOUNDED_F=0, candidate
# arm F = LAMBDA_VM_ROUTE2_BOUNDED_F=1. 3 named blocks x 2 reps alternating (rep 1 C F, rep 2 F C),
# contamination guard, every proof verified under its own arm, early statement, host-built trees.
# Before the timing rows: the box-tier cross-rule test (a Double proof refused by the DoubleC2
# verifier and vice versa) and, per block, the F proof under the C verifier (must refuse).
# Gate B (pre-registered): F total - C total (mean of 2) <= +0.20 / +0.30 / +0.20 s on
# 25475471 / 25481021 / 26427147; all verified; host_trees 0.
# Usage: bash r2-8f.sh <EXPECT_HEAD>
set -euo pipefail
EXPECT_HEAD=$1
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
WT=/root/zf/r2-admission-wt
OUT=/root/zf/r2-8f/$EXPECT_HEAD; mkdir -p $OUT
say() { echo "R28F $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
# The whole script, builds and the test included, runs under the n21 timing lock.
exec 8>/root/zf/n21-timing.lock
flock -w 1800 8 || { echo "VERDICT: R28F LOCK TIMEOUT"; exit 9; }
gpu_idle || { echo "VERDICT: R28F GPU BUSY"; exit 9; }
git -C $WT fetch -q origin zf/route2-proto
git -C $WT checkout -q --detach $EXPECT_HEAD
[ "$(git -C $WT rev-parse HEAD)" = "$EXPECT_HEAD" ] || { echo "VERDICT: R28F HEAD MISMATCH"; exit 3; }
(cd $WT && nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build.log 2>&1) || { tail -30 $OUT/build.log; echo "VERDICT: R28F BUILD FAILED"; exit 1; }
if grep -aq 'empty cubin stubs' $OUT/build.log; then echo "VERDICT: R28F STUB CUBINS"; exit 1; fi
cp $WT/target/release/cli $OUT/cli
[ -f $WT/executor/program_artifacts/asm/all_instructions_64.elf ] || { echo "VERDICT: R28F NO ASM ELF"; exit 1; }
fails=0
# The cross-rule test (box tier: proves two small blocks on the host).
trc=0; (cd $WT && cargo test --release -p lambda-vm-prover --lib -j 24 -- \
  tests::block_whir_b3_tests::a_blake3_base_under_each_c2_rule_refuses_the_others_proof --exact --nocapture \
  > $OUT/crossrule.log 2>&1) || trc=$?
say "CROSSRULE rc=$trc $(grep -a 'B3 C2 RULE\|test result' $OUT/crossrule.log | tr '\n' ' ' | cut -c1-400)"
[ "$trc" = 0 ] || fails=$((fails+1))
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
sha256sum $OUT/cli $E | sed 's/^/SHA /' | tee -a $OUT/summary.log
wait_idle() { for i in $(seq 1 40); do gpu_idle && return 0; sleep 15; done; say "GPU busy"; echo "VERDICT: R28F GPU BUSY"; exit 9; }
for rep in 1 2; do
  for b in 25475471 25481021 26427147; do
    if [ $rep = 1 ]; then arms="C F"; else arms="F C"; fi
    for arm in $arms; do
      sw=0; [ $arm = F ] && sw=1
      L=$OUT/$b.$arm.$rep
      for try in 1 2; do
        wait_idle
        # foreign provers or compute apps seen during this prove (ours is one app)
        ( while sleep 0.5; do echo "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) $(pgrep -fc 'cli.* prove ' || true)"; done ) > $L.others 2>/dev/null & SMP=$!
        rc=0; LAMBDA_VM_ROUTE2_BOUNDED_F=$sw /usr/bin/time -v $OUT/cli prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
        kill $SMP 2>/dev/null || true; wait $SMP 2>/dev/null || true
        apps=$(awk 'BEGIN{m=0}{if($1>m)m=$1}END{print m}' $L.others); provers=$(awk 'BEGIN{m=0}{if($2>m)m=$2}END{print m}' $L.others)
        if [ "$apps" -le 1 ] && [ "$provers" -le 2 ]; then break; fi
        say "CONTAMINATED $b $arm rep$rep try$try apps=$apps provers=$provers (rerun once)"
      done
      vrc=0; LAMBDA_VM_ROUTE2_BOUNDED_F=$sw $OUT/cli verify $L.proof $E --time > $L.verify.log 2>&1 || vrc=$?
      ver=$(grep -hcE 'Verification succeeded' $L.verify.log || true)
      raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
      l1=$(grep -h '^BLOCK LEVEL 1:' $L.log | sed -E 's/.*prove ([0-9.]+) · end ([0-9.]+)/L1prove=\1 L1end=\2/' | tail -1 || true)
      rows=$(grep -h '^BLOCK LEVEL [0-9] ROWS:' $L.log | sed -E 's/BLOCK LEVEL ([0-9]+) ROWS: ([0-9]+) .*padded rows ([0-9]+).*/L\1=\2,\3/' | tr '\n' ' ' || true)
      early=$(grep -ah 'BLOCK EARLY STATEMENT' $L.log | sed -E 's/.*lead ([0-9.]+)s · ([^·]*) ·.*/early_lead=\1 \2/' | tail -1 || true)
      host=$(grep -acE 'BATCHED ARGUE TREE ON THE HOST' $L.log || true)
      [ "$rc" = 0 ] && [ "$vrc" = 0 ] && [ "$ver" -ge 1 ] && [ "$host" = 0 ] || fails=$((fails+1))
      say "ROW $b $arm rep$rep rc=$rc vrc=$vrc verified=$ver total=$raw $l1 rows=[$rows] host_trees=$host [$early]"
    done
    if [ $rep = 1 ]; then
      # The F proof under the C verifier: another level-1 program, refused.
      xrc=0; LAMBDA_VM_ROUTE2_BOUNDED_F=0 $OUT/cli verify $OUT/$b.F.1.proof $E > $OUT/$b.cross.log 2>&1 || xrc=$?
      if [ "$xrc" = 0 ]; then fails=$((fails+1)); say "CROSS $b ACCEPTED (must refuse)"; else say "CROSS $b refused rc=$xrc: $(grep -aiE 'error|refus|not verify' $OUT/$b.cross.log | head -1 | cut -c1-200)"; fi
    fi
  done
done
say "MEANS $(grep -h '^R28F .* ROW ' $OUT/summary.log | awk '{b=$4; a=$5; for(i=1;i<=NF;i++) if($i ~ /^total=/){split($i,t,"="); s[b" "a]+=t[2]; n[b" "a]++}} END{for(k in s) printf "%s=%.3f ", k, s[k]/n[k]}')"
echo "VERDICT: R28F DONE fails=$fails (gate B: F - C mean total <= +0.20 / +0.30 / +0.20 s; all verified; host_trees 0)" | tee -a $OUT/summary.log
