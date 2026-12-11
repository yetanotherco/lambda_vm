#!/bin/bash
# The two-physical-cards gate (review round 2): one process, LAMBDA_VM_CARDS=0,1, a native build for
# both cards' SM. EXPECT_HEAD = the tree rsynced to /root/zf/zcc/src (its .head file).
set -euo pipefail
EXPECT_HEAD=${EXPECT_HEAD:?}
OUT=/root/zf/zcc/twocard-$EXPECT_HEAD; mkdir -p $OUT
SRC=/root/zf/zcc/src
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
[ "$(cat $SRC/.head)" = "$EXPECT_HEAD" ] || { echo "HEAD mismatch: $(cat $SRC/.head)"; exit 8; }
# A fresh vastai/base-image (cuda-13.1): build tools and rustup once (the repo pins its toolchain).
if ! command -v cargo > /dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq > $OUT/apt.log 2>&1
  apt-get install -y -qq build-essential pkg-config libssl-dev clang cmake bc > $OUT/apt.log 2>&1
  curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none > $OUT/rustup.log 2>&1
fi
[ -x /usr/local/cuda/bin/nvcc ] || { echo "no nvcc"; exit 9; }
( cd $SRC; rustup show active-toolchain || rustup toolchain install ) > $OUT/toolchain.log 2>&1
nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,memory.used --format=csv | tee $OUT/gpus.txt
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -ge 2 ] || { echo "fewer than two cards"; exit 9; }
for u in $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); do [ "$u" -lt 500 ] || { echo "GPU busy"; exit 9; }; done
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "GPU busy"; exit 9; }
cd $SRC
t0=$(date +%s)
cargo test --release -p math-cuda --features test-faults --lib --no-run > $OUT/build.log 2>&1 || { echo "build FAILED"; tail -30 $OUT/build.log; exit 1; }
echo "test build $(( $(date +%s) - t0 )) s; $(grep 'zcc:' $OUT/build.log | tail -1)"
LAMBDA_VM_CARDS=0,1 cargo test --release -p math-cuda --features test-faults --lib -- --ignored --exact \
  argue_fused::compiled::tests::compiled_walks_on_two_physical_cards --nocapture --test-threads=1 > $OUT/twocard.log 2>&1 || true
grep -E "two-card|panicked|test result" $OUT/twocard.log
# The single-card parity on each card too (every program, every case).
for c in 0 1; do
  CUDA_VISIBLE_DEVICES=$c cargo test --release -p math-cuda --features test-faults --lib -- --exact \
    argue_fused::compiled::tests::compiled_walks_make_the_interpreters_sums --nocapture --test-threads=1 > $OUT/parity-$c.log 2>&1 || true
  echo "card $c: $(grep -E 'compiled zerocheck parity|test result' $OUT/parity-$c.log | tr '\n' ' ')"
done
if grep -q 'two-card compiled zerocheck: PASS' $OUT/twocard.log && grep -q 'test result: ok. 1 passed' $OUT/twocard.log; then
  echo "VERDICT: two-card PASS"
else
  echo "VERDICT: two-card FAIL"
fi
