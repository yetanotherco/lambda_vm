#!/bin/bash
# zcc PR gates on n24 (one card), round 2. EXPECT_HEAD is the branch head rsynced to /root/zf/zcc/src
# (its .head file). Steps (STEPS, comma list, default all):
#  build   cold build of the compiled units (no persistent cache exists any more: touching build.rs
#          reruns every nvcc), peak RSS, sum of cubin sizes, stripped cli sizes base vs head
#  parity  the card parity test on its own, the way `make test-math-cuda` runs it (exactly one test
#          passed, positive case count), plus the host matcher tests
#  bytes   v0.3.1 cli (/root/zf/stage-v031/cli) vs head, deterministic grind + fixed trace hash,
#          25475471, compression 3, two runs each, all four proofs identical; cli-cpu verifies head
#  nsys    one head prove under nsys: compiled walk kernels (zcg_/zcr_) launched in the real proof
set -euo pipefail
EXPECT_HEAD=${EXPECT_HEAD:?}
OUT=/root/zf/zcc/pr-$EXPECT_HEAD; mkdir -p $OUT; cd $OUT
SRC=/root/zf/zcc/src; ELF=/root/zf/stage-v031/ethrex_gp2.elf; IN=/root/zf/v031/inB
STEPS=${STEPS:-build,parity,bytes,nsys}
export PATH=/root/.cargo/bin:$PATH CUDA_HOME=/usr/local/cuda
[ "$(cat $SRC/.head)" = "$EXPECT_HEAD" ] || { echo "HEAD mismatch: $(cat $SRC/.head)"; exit 8; }
idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "GPU busy used=$used apps=$apps"; exit 9; fi
}
idle
if [[ $STEPS == *build* ]]; then
  touch $SRC/crypto/math-cuda/build.rs
  t0=$(date +%s.%N)
  TIMEV=; [ -x /usr/bin/time ] && TIMEV="/usr/bin/time -v"
  ( cd $SRC; $TIMEV cargo build --release -p cli --features cuda ) > build-cold.log 2>&1 || { echo "build FAILED"; tail -30 build-cold.log; exit 1; }
  echo "cold build (math-cuda and dependents) $(echo "$(date +%s.%N) - $t0" | bc) s, peak RSS $(grep 'Maximum resident' build-cold.log | awk '{print $NF}' || true) KiB"
  grep -E "zcc:" build-cold.log
  t0=$(date +%s.%N)
  ( cd $SRC; cargo build --release -p cli --features cuda ) > build-noop.log 2>&1
  echo "no-change rebuild $(echo "$(date +%s.%N) - $t0" | bc) s ($(grep -c 'zcc:' build-noop.log || true) zcc lines: the script did not rerun)"
  out=$(ls -td $SRC/target/release/build/math-cuda-*/out | head -1)
  echo "cubins: $(ls $out/zcc_*.cubin | wc -l) files, $(cat $out/zcc_*.cubin | wc -c) bytes"
  cp $SRC/target/release/cli ./cli
  for b in ./cli /root/zf/stage-v031/cli /root/zf/zccbin/cli; do
    [ -f $b ] || continue
    strip -o stripped.tmp $b; echo "$b: sha $(sha256sum $b | cut -c1-8), $(stat -c %s $b) bytes, stripped $(stat -c %s stripped.tmp)"
  done
fi
[ -f ./cli ] || cp $SRC/target/release/cli ./cli
sha256sum cli | tee cli.sha
export CUDA_VISIBLE_DEVICES=0
if [[ $STEPS == *parity* ]]; then
  idle
  ( cd $SRC; cargo test --release -p math-cuda --features test-faults --lib -- --exact \
      argue_fused::compiled::tests::compiled_walks_make_the_interpreters_sums --nocapture --test-threads=1 ) > parity.log 2>&1 || true
  if grep -q 'test result: ok. 1 passed' parity.log && grep -Eq 'compiled zerocheck parity: [1-9][0-9]* cases' parity.log; then
    echo "parity PASS: $(grep 'compiled zerocheck parity' parity.log)"
  else
    echo "parity FAIL"; grep -E "panicked|differ|assert|left|right" -A3 parity.log | head -30
  fi
  ( cd $SRC; cargo test --release -p math-cuda --features test-faults --lib argue_fused:: -- --test-threads=1 ) > host.log 2>&1 || true
  grep -E "^test result|FAILED|panicked" host.log | head
fi
if [[ $STEPS == *bytes* ]]; then
  idle
  printf '%s\n' $IN/input_25475471.bin > one
  for arm in base1 head1 base2 head2; do
    case $arm in base*) bin=/root/zf/stage-v031/cli;; *) bin=./cli;; esac
    rm -rf b-$arm
    LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1 $bin prove $ELF --inputs one --output-dir b-$arm --compression 3 > bytes-$arm.log 2>&1 || echo "bytes $arm FAILED"
  done
  for a in base2 head1 head2; do
    if cmp -s b-base1/001-input_25475471.proof b-$a/001-input_25475471.proof; then echo "bytes base1 == $a"; else echo "BYTES DIFFER base1 vs $a"; fi
  done
  /root/zf/stage-v031/cli-cpu verify b-head1/001-input_25475471.proof $ELF --compression 3 > verify-bytes.log 2>&1 && echo "verify head bytes OK (stock v0.3.1 cli-cpu)" || echo "verify head FAILED"
fi
if [[ $STEPS == *nsys* ]]; then
  idle
  printf '%s\n' $IN/input_25475471.bin > one
  rm -rf n-head
  nsys profile -o nsys-head -f true --trace=cuda --stats=false ./cli prove $ELF --inputs one --output-dir n-head --compression 3 > nsys.log 2>&1 || echo "nsys prove FAILED"
  nsys stats -r cuda_gpu_kern_sum -f csv -o nsys-kern nsys-head.nsys-rep > /dev/null 2>&1 || true
  f=$(ls nsys-kern*.csv | head -1)
  echo "compiled walk kernels in the head proof: $(grep -cE 'zc[gr]_' $f) distinct"
  grep -E 'zc[gr]_' $f | head -40
fi
echo "VERDICT: zcc-pr round 2 done"
