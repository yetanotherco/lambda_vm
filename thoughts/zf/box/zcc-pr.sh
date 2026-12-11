#!/bin/bash
# zcc PR-shape gates on n24 (one card). EXPECT_HEAD is the branch head rsynced to /root/zf/zcc/src.
# 1 build cold (empty cubin cache) and warm (cache hit) with timings
# 2 card parity test (every generated program vs the interpreter)
# 3 byte identity: v0.3.1 cli (/root/zf/stage-v031/cli) vs head, deterministic grind + fixed trace hash,
#   25475471, two runs each, cmp all four; cli-cpu verify head's proof
# 4 A/B timing base vs head, series IN1 IN1 IN2 IN3, B H H B B H H B
set -euo pipefail
EXPECT_HEAD=${EXPECT_HEAD:?}
OUT=/root/zf/zcc/pr-$EXPECT_HEAD; mkdir -p $OUT; cd $OUT
SRC=/root/zf/zcc/src; ELF=/root/zf/stage-v031/ethrex_gp2.elf; IN=/root/zf/v031/inB
export PATH=/root/.cargo/bin:$PATH CUDA_HOME=/usr/local/cuda
[ "$(cat $SRC/.head)" = "$EXPECT_HEAD" ] || { echo "HEAD mismatch: $(cat $SRC/.head)"; exit 8; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "GPU busy used=$used apps=$apps"; exit 9; fi
if [[ ${STEPS:-build,parity,bytes,ab} == *build* ]]; then
  rm -rf ~/.cache/lambda-vm-zcc
  touch $SRC/crypto/math-cuda/build.rs
  t0=$(date +%s.%N); ( cd $SRC; cargo build --release -p cli --features cuda ) > build-cold.log 2>&1 || { echo "build FAILED"; tail -30 build-cold.log; exit 1; }
  echo "cold build $(echo "$(date +%s.%N) - $t0" | bc) s"; grep -E "zcc:" build-cold.log
  touch $SRC/crypto/math-cuda/build.rs
  t0=$(date +%s.%N); ( cd $SRC; cargo build --release -p cli --features cuda ) > build-warm.log 2>&1
  echo "warm build $(echo "$(date +%s.%N) - $t0" | bc) s"; grep -E "zcc:" build-warm.log
fi
cp $SRC/target/release/cli ./cli; sha256sum cli | tee cli.sha
export CUDA_VISIBLE_DEVICES=0
if [[ ${STEPS:-build,parity,bytes,ab} == *parity* ]]; then
  ( cd $SRC; cargo test --release -p math-cuda --lib -- --ignored --exact argue_fused::compiled::tests::compiled_walks_make_the_interpreters_sums --nocapture ) > parity.log 2>&1 && echo "parity PASS: $(grep 'compiled zerocheck parity' parity.log)" || { echo "parity FAIL"; grep -E "panicked|differ|assert" -A3 parity.log | head -20; }
fi
if [[ ${STEPS:-build,parity,bytes,ab} == *bytes* ]]; then
  printf '%s\n' $IN/input_25475471.bin > one
  for arm in base1 head1 base2 head2; do
    case $arm in base*) bin=/root/zf/stage-v031/cli;; *) bin=./cli;; esac
    rm -rf b-$arm
    LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1 $bin prove $ELF --inputs one --output-dir b-$arm --compression 3 > bytes-$arm.log 2>&1 || echo "bytes $arm FAILED"
  done
  for a in base2 head1 head2; do cmp -s b-base1/001-input_25475471.proof b-$a/001-input_25475471.proof && echo "bytes base1 == $a" || echo "BYTES DIFFER base1 vs $a"; done
  /root/zf/stage-v031/cli-cpu verify b-head1/001-input_25475471.proof $ELF --compression 3 > verify-bytes.log 2>&1 && echo "verify head bytes OK" || echo "verify head FAILED"
fi
if [[ ${STEPS:-build,parity,bytes,ab} == *ab* ]]; then
  printf '%s\n' $IN/input_25475471.bin $IN/input_25475471.bin $IN/input_25481021.bin $IN/input_26427147.bin > series
  i=0
  for arm in B H H B B H H B; do
    i=$((i+1)); case $arm in B) bin=${BASE_CLI:-/root/zf/stage-v031/cli};; H) bin=./cli;; esac
    rm -rf p-$i-$arm
    $bin prove $ELF --inputs series --output-dir p-$i-$arm --compression 3 > ab-$i-$arm.log 2>&1 || echo "ab $i $arm FAILED"
    grep "BLOCK SERIES [0-9]" ab-$i-$arm.log | sed -E 's/.*input_([0-9]+).bin · levels ([0-9.]+)s · wall ([0-9.]+)s.*/'"$i $arm"' \1 \2 \3/'
  done
  for f in p-2-H/*.proof; do /root/zf/stage-v031/cli-cpu verify $f $ELF --compression 3 > /dev/null 2>&1 && echo "verify $(basename $f) OK" || echo "verify $(basename $f) FAILED"; done
fi
echo "VERDICT: zcc-pr done"
