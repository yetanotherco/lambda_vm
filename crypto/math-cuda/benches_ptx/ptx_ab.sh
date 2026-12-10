#!/bin/bash
# ptx_ab.sh <tag>: measure-only A/B of the PTX reduce128 arm on one card (n24).
# A = default build, B = LAMBDA_VM_GL_PTX_REDUCE=1. Same source tree (EXPECT_HEAD).
set -euo pipefail
EXPECT_HEAD=${EXPECT_HEAD:?}
TAG=$1; OUT=/root/zf/ptx/$TAG; mkdir -p $OUT; LOG=$OUT/ab.log
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda CARGO_BUILD_JOBS=28
say() { echo "PTX $(date -u +%H:%M:%S) $*" | tee -a $LOG; }
idle() { local u a; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '); a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true); [ "$u" -lt 500 ] && [ "$a" -eq 0 ]; }
idle || { echo "VERDICT: REFUSED card busy"; exit 9; }
SRC=${SRC:-/root/zf/ptx/src}
[ "$(cat $SRC/HEAD_SHA)" = "$EXPECT_HEAD" ] || { echo "VERDICT: REFUSED head"; exit 4; }
cd $SRC
# 1. registers/spills of the production kernels, both arms
for arm in A B; do d=""; [ $arm = B ] && d=-DGL_PTX_REDUCE
  nvcc --cubin -O3 -std=c++17 -arch sm_120 $d -o $OUT/sumcheck-$arm.cubin crypto/math-cuda/kernels/sumcheck.cu 2>/dev/null
  cuobjdump -res-usage $OUT/sumcheck-$arm.cubin | grep -A1 "zc_round_gruen\b" | tail -1 | sed "s/^/res $arm zc_round_gruen: /" | tee -a $LOG
  cuobjdump -sass -fun zc_round_gruen $OUT/sumcheck-$arm.cubin | grep -cE '^\s+/\*[0-9a-f]{4}\*/' | sed "s/^/sass $arm zc_round_gruen instrs: /" | tee -a $LOG
done
# 2. builds
say "build A"; cargo build --release --locked -p cli --features cuda > $OUT/build-A.log 2>&1; cp target/release/cli $OUT/cli-A
say "build B"; LAMBDA_VM_GL_PTX_REDUCE=1 cargo build --release --locked -p cli --features cuda > $OUT/build-B.log 2>&1; cp target/release/cli $OUT/cli-B
cmp -s $OUT/cli-A $OUT/cli-B && { echo "VERDICT: INVALID arms identical"; exit 5; }
# 3. device KATs through the B arm (existing tests)
say "math-cuda tests B"
set +e
LAMBDA_VM_GL_PTX_REDUCE=1 cargo test --release -p math-cuda --test goldilocks --test ext3_edge --test ext3 --test sumcheck > $OUT/tests-B.log 2>&1; trc=$?
set -e
grep -E "^test result" $OUT/tests-B.log | tee -a $LOG; say "tests B rc $trc"
# 4. runs: A B B A, each one resident process: warm-up + 3 blocks x 2
G=/root/zf/pocpair/in; ELF=$G/gp2.elf
W="LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1 LAMBDA_VM_BASE_SPLIT=1"
for run in A1 B1 B2 A2; do arm=${run:0:1}; R=$OUT/$run; mkdir -p $R/out
  { echo $G/25475471.ssz; for r in 1 2; do for b in 25475471 25481021 26427147; do echo $G/$b.ssz; done; done; } > $R/list
  idle || sleep 20
  set +e; env $W CUDA_VISIBLE_DEVICES=0 timeout 900 $OUT/cli-$arm prove $ELF --inputs $R/list --output-dir $R/out --compression 4 > $R/prove.log 2>&1; rc=$?; set -e
  say "$run rc $rc"; grep "BLOCK SERIES" $R/prove.log | cut -c1-200 | tee -a $LOG
  grep -o "zc rounds [0-9.]*s" $R/prove.log | awk -v r=$run '{s+=$3} END {printf "%s zc-rounds sum %.3fs over %d lines\n", r, s, NR}' | tee -a $LOG
  (cd $R/out && sha256sum * | cut -c1-16 | tr '\n' ' ') | sed "s/^/$run hashes: /" | tee -a $LOG; echo | tee -a $LOG
done
# 5. verify one proof per block per arm (files 2..4 = first series)
for run in A1 B1; do for i in 2 3 4; do f=$(ls $OUT/$run/out/ | sed -n ${i}p); [ -n "$f" ] || continue
  $OUT/cli-A verify $OUT/$run/out/$f $ELF --compression 4 > $OUT/verify-$run-$i.log 2>&1 && v=ok || v=FAIL
  say "verify $run $f: $v $(tail -1 $OUT/verify-$run-$i.log | cut -c1-120)"; done; done
echo "VERDICT: RAN (see $LOG)"
