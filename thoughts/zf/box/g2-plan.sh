#!/bin/bash
# G2 step 1 (plan only, ZF_POC_PLAN=1): each block's chain plan under the closing binding
# (ZF_POC_PINNED=1) and, for reference, today's bound chain's real per-level rows are in G0.
# Only the base runs (its card part), nothing at a level is proved. n24 only.
# Usage: g2-plan.sh <EXPECT_HEAD>
set -euo pipefail
EXPECT_HEAD=$1
W=/root/zf/pinned; S=$W/src; R=$W/g2/$EXPECT_HEAD
[ "$(cat $S/HEAD_SHA)" = "$EXPECT_HEAD" ] || { echo "HEAD mismatch: $(cat $S/HEAD_SHA)"; exit 3; }
m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$m" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "BUSY: gpu mem $m apps $apps"; exit 9; fi
. /root/.cargo/env
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
mkdir -p $R
cd $S
if [ ! -x $W/bin/cli-$EXPECT_HEAD ]; then
  cargo build --release -p cli --features cuda -j 30 > $R/build.log 2>&1 || { tail -30 $R/build.log; echo "VERDICT: BUILD FAILED"; exit 4; }
  mkdir -p $W/bin; cp target/release/cli $W/bin/cli-$EXPECT_HEAD
fi
BIN=$W/bin/cli-$EXPECT_HEAD
IN=/root/zf/vstep0/in
for b in 25475471 25481021 26427147; do
  echo $IN/$b.ssz > $R/list-$b
  ZF_POC_PINNED=1 ZF_POC_PLAN=1 timeout 600 $BIN prove $IN/gp2.elf --inputs $R/list-$b --output-dir $R/out-plan-$b --compression 4 > $R/plan-$b.log 2>&1 || true
  echo "== $b"; grep -E "G2 PLAN|ZF_POC_PLAN|rror" $R/plan-$b.log | cut -c1-300
done
echo "VERDICT: done, read the G2 PLAN lines"
