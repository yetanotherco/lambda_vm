#!/bin/bash
# G2 (measure only): closing chain (ZF_POC_PINNED=1: one prepared stack a level, opened once
# after the last group) vs today's bound chain (ZF_POC_PINNED=0), same binary, same head,
# series [25475471 warm-up, 25475471, 25481021, 26427147], arms alternated C P C P. n24 only.
# Usage: g2-pinned.sh <EXPECT_HEAD> [rounds]
set -euo pipefail
EXPECT_HEAD=$1; ROUNDS=${2:-2}; ARMS=${ARMS:-"control pinned"}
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
printf '%s\n' $IN/25475471.ssz $IN/25475471.ssz $IN/25481021.ssz $IN/26427147.ssz > $R/list
for i in $(seq 1 $ROUNDS); do
  for mode in $ARMS; do
    out=$R/out-$mode-$i; rm -rf $out
    e=(ZF_POC_PINNED=1)
    case $mode in
      control) e=(ZF_POC_PINNED=0) ;;
      pinned) ;;
      nostore) e+=(ZF_POC_CLOSING_STORE=0) ;;
      storeall) e+=(ZF_POC_CLOSING_STORE=all) ;;
      retired) e+=(LAMBDA_VM_LEVELS_STACKS=retired) ;;
    esac
    env "${e[@]}" timeout 900 $BIN prove $IN/gp2.elf --inputs $R/list --output-dir $out --compression 4 > $R/$mode-$i.log 2>&1 || echo "$mode-$i rc=$?"
    echo "== $mode-$i"; grep -E "BLOCK SERIES [0-9]|G0 RESULT|G0 LEVEL|G2 CLOSING|POC PINNED (verify|probe|file)" $R/$mode-$i.log | cut -c1-330
  done
done
echo "VERDICT: done, read the G0/G2 lines"
