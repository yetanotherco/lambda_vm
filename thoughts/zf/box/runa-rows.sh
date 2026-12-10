#!/bin/bash
# Run A rows pass: level padded rows per arm, one untimed prove each (D=8ddfab8ba bins 2^0, E=27738031d default).
# Runs after runa-bins.sh, in a second worktree /root/zf/runa-bins/wt2.
set -euo pipefail
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
OUT=/root/zf/runa-bins/rows; mkdir -p $OUT
cd /root/zf/runa-bins/wt
for pair in "8ddfab8ba B" "27738031d A"; do
  set -- $pair
  git checkout -q --detach $1
  [ "$(git rev-parse --short=9 HEAD)" = "$1" ] || { echo "VERDICT: ROWS HEAD MISMATCH"; exit 1; }
  nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build.$2.log 2>&1 || { tail -20 $OUT/build.$2.log; echo "VERDICT: ROWS BUILD FAILED"; exit 1; }
  cp target/release/cli $OUT/cli.$2
done
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
for b in 25475471 25481021 26427147; do
  for arm in A B; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 500 ] || { echo "VERDICT: ROWS GPU BUSY"; exit 9; }
    $OUT/cli.$arm prove $E --input $IN/$b.ssz -o $OUT/$b.$arm.proof --time > $OUT/$b.$arm.log 2>&1
    echo "ROWS $b $arm $(grep -h 'ROWS:.*padded' $OUT/$b.$arm.log | tr '\n' ' ') $(grep -h 'BASE BYTES' $OUT/$b.$arm.log | cut -c1-60)"
  done
done | tee $OUT/summary.log
echo "VERDICT: ROWS DONE"
