#!/bin/bash
# zcc PR gates on n24 (one card), round 3. EXPECT_HEAD is the branch head rsynced to /root/zf/zcc/src
# (its .head file). Steps (STEPS, comma list, default all):
#  build   cold build of the compiled units (touching build.rs reruns every nvcc), sum of cubin sizes,
#          stripped cli sizes base vs head
#  gate    `make test-math-cuda` (GPU Group 1: the math-cuda suite, the exact card parity with a positive
#          case count, the role-change owner test on two aliased backends)
#  bytes   v0.3.1 cli (/root/zf/stage-v031/cli) vs head, deterministic grind + fixed trace hash,
#          25475471, compression 3, two runs each, all four proofs identical; cli-cpu verifies head
#  nsys    one head prove under nsys: compiled walk kernels (zcg_/zcr_) launched in this run's proof
# Any failed command or check is said as "FAIL: ..." and the script exits non-zero with
# "VERDICT: zcc-pr FAIL".
set -euo pipefail
EXPECT_HEAD=${EXPECT_HEAD:?}
OUT=/root/zf/zcc/pr-$EXPECT_HEAD; mkdir -p $OUT; cd $OUT
SRC=/root/zf/zcc/src; ELF=/root/zf/stage-v031/ethrex_gp2.elf; IN=/root/zf/v031/inB
STEPS=${STEPS:-build,gate,bytes,nsys}
# Every token must be a known step: an unknown or old name (for example `parity`) must not select nothing
# and still print PASS.
[ -n "$STEPS" ] || { echo "FAIL: STEPS is empty"; echo "VERDICT: zcc-pr FAIL"; exit 2; }
IFS=, read -r -a _steps <<< "$STEPS"
for _s in "${_steps[@]}"; do
  case $_s in build|gate|bytes|nsys) ;; *) echo "FAIL: unknown step '$_s' in STEPS=$STEPS (known: build, gate, bytes, nsys)"; echo "VERDICT: zcc-pr FAIL"; exit 2;; esac
done
STEPS=",$STEPS,"
export PATH=/root/.cargo/bin:$PATH CUDA_HOME=/usr/local/cuda
[ "$(cat $SRC/.head)" = "$EXPECT_HEAD" ] || { echo "HEAD mismatch: $(cat $SRC/.head)"; exit 8; }
idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "GPU busy used=$used apps=$apps"; exit 9; fi
}
fail=0
bad() { echo "FAIL: $*"; fail=1; }
idle
if [[ $STEPS == *,build,* ]]; then
  touch $SRC/crypto/math-cuda/build.rs
  t0=$(date +%s.%N)
  ( cd $SRC; cargo build --release -p cli --features cuda ) > build-cold.log 2>&1 || { echo "FAIL: build"; tail -30 build-cold.log; echo "VERDICT: zcc-pr FAIL"; exit 1; }
  echo "cold build (math-cuda and dependents) $(echo "$(date +%s.%N) - $t0" | bc) s"
  grep -E "zcc:" build-cold.log || true
  out=$(ls -td $SRC/target/release/build/math-cuda-*/out | head -1)
  echo "cubins: $(ls $out/zcc_*.cubin | wc -l) files, $(cat $out/zcc_*.cubin | wc -c) bytes"
  cp $SRC/target/release/cli ./cli
  for b in ./cli /root/zf/stage-v031/cli; do
    strip -o stripped.tmp $b; echo "$b: sha $(sha256sum $b | cut -c1-8), $(stat -c %s $b) bytes, stripped $(stat -c %s stripped.tmp)"
  done
fi
[ -f ./cli ] || cp $SRC/target/release/cli ./cli
sha256sum cli | tee cli.sha
export CUDA_VISIBLE_DEVICES=0
if [[ $STEPS == *,gate,* ]]; then
  idle
  status=0
  ( cd $SRC; make test-math-cuda ) > gate.log 2>&1 || status=$?
  grep -E "^test result|compiled zerocheck parity|kept its owner|panicked|FAILED" gate.log | head -20 || true
  [ $status -eq 0 ] || bad "make test-math-cuda exit $status"
  grep -q 'compiled zerocheck parity: 69 cases' gate.log || bad "parity is not 69 cases"
  grep -q 'the session kept its owner on both backends' gate.log || bad "owner test marker missing"
fi
if [[ $STEPS == *,bytes,* ]]; then
  idle
  printf '%s\n' $IN/input_25475471.bin > one
  for arm in base1 head1 base2 head2; do
    case $arm in base*) bin=/root/zf/stage-v031/cli;; *) bin=./cli;; esac
    rm -rf b-$arm
    LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1 $bin prove $ELF --inputs one --output-dir b-$arm --compression 3 > bytes-$arm.log 2>&1 || bad "prove $arm"
  done
  for a in base2 head1 head2; do
    if cmp -s b-base1/001-input_25475471.proof b-$a/001-input_25475471.proof; then echo "bytes base1 == $a"; else bad "bytes differ: base1 vs $a"; fi
  done
  if /root/zf/stage-v031/cli-cpu verify b-head1/001-input_25475471.proof $ELF --compression 3 > verify-bytes.log 2>&1; then
    echo "verify head bytes OK (stock v0.3.1 cli-cpu)"
  else
    bad "stock cli-cpu rejects the head proof"
  fi
fi
if [[ $STEPS == *,nsys,* ]]; then
  idle
  printf '%s\n' $IN/input_25475471.bin > one
  rm -rf n-head nsys-head.nsys-rep nsys-head.sqlite nsys-kern*.csv
  nsys profile -o nsys-head -f true --trace=cuda --stats=false ./cli prove $ELF --inputs one --output-dir n-head --compression 3 > nsys.log 2>&1 || bad "nsys prove"
  nsys stats -r cuda_gpu_kern_sum -f csv -o nsys-kern nsys-head.nsys-rep > /dev/null 2>&1 || bad "nsys stats"
  f=$(ls nsys-kern*.csv 2>/dev/null | head -1 || true)
  n=0; [ -n "$f" ] && n=$(grep -cE 'zc[gr]_' "$f" || true)
  echo "compiled walk kernels in this run's head proof: $n distinct"
  [ "$n" -gt 0 ] || bad "no compiled walk kernel in the head proof"
fi
if [ $fail -eq 0 ]; then echo "VERDICT: zcc-pr PASS"; else echo "VERDICT: zcc-pr FAIL"; exit 1; fi
