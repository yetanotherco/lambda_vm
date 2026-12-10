#!/bin/bash
# G0 (measure only): pinned chain (ZF_POC_PINNED=1) vs today's bound chain, same binary, same head.
# n24 only. Usage: g0-pinned.sh <EXPECT_HEAD>
set -euo pipefail
EXPECT_HEAD=$1
W=/root/zf/pinned; S=$W/src; R=$W/runs/$EXPECT_HEAD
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
for i in 1 2; do
  for mode in control pinned; do
    out=$R/out-$mode-$i; rm -rf $out
    env_pinned=0; [ $mode = pinned ] && env_pinned=1
    ZF_POC_PINNED=$env_pinned timeout 900 $BIN prove $IN/gp2.elf --inputs $R/list --output-dir $out --compression 4 > $R/$mode-$i.log 2>&1 || echo "$mode-$i rc=$?"
    echo "== $mode-$i"; grep -E "BLOCK SERIES [0-9]|G0 RESULT|POC PINNED (verify|probe|file)" $R/$mode-$i.log | cut -c1-330
  done
done
echo "VERDICT: done, read the G0 lines"
