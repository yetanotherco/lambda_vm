#!/bin/bash
# The two-physical-cards gate (review rounds 2 and 3): one process, LAMBDA_VM_CARDS=0,1, a native build
# for both cards' SM, the role-change owner test on the two cards, then the single-card parity on each
# card. EXPECT_HEAD = the tree rsynced to /root/zf/zcc/src (its .head file). Every cargo status is kept;
# any failure or missing required line prints "FAIL: ..." and exits non-zero with
# "VERDICT: two-card FAIL".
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
cargo test --release -p math-cuda --features test-faults --lib --no-run > $OUT/build.log 2>&1 || { echo "FAIL: build"; tail -30 $OUT/build.log; echo "VERDICT: two-card FAIL"; exit 1; }
echo "test build $(( $(date +%s) - t0 )) s; $(grep 'zcc:' $OUT/build.log | tail -1)"

fail=0
bad() { echo "FAIL: $*"; fail=1; }

status=0
LAMBDA_VM_CARDS=0,1 cargo test --release -p math-cuda --features test-faults --lib -- --ignored --exact \
  argue_fused::compiled::tests::compiled_walks_on_two_physical_cards --nocapture --test-threads=1 > $OUT/twocard.log 2>&1 || status=$?
grep -E "two-card|panicked|test result" $OUT/twocard.log || true
[ $status -eq 0 ] || bad "two-card test exit $status"
grep -q 'test result: ok. 1 passed' $OUT/twocard.log || bad "two-card: not exactly one test passed"
grep -q 'two-card compiled zerocheck: PASS' $OUT/twocard.log || bad "two-card marker missing"

status=0
LAMBDA_VM_CARDS=0,1 cargo test --release -p math-cuda --features test-faults --lib -- --ignored --exact \
  argue_fused::compiled::tests::a_role_change_during_setup_keeps_the_sessions_owner --nocapture --test-threads=1 > $OUT/owner.log 2>&1 || status=$?
echo "owner: $(grep -E 'kept its owner|panicked|test result' $OUT/owner.log | tr '\n' ' ')"
[ $status -eq 0 ] || bad "owner test exit $status"
grep -q 'test result: ok. 1 passed' $OUT/owner.log || bad "owner: not exactly one test passed"
grep -q 'the session kept its owner on both backends' $OUT/owner.log || bad "owner marker missing"

for c in 0 1; do
  status=0
  CUDA_VISIBLE_DEVICES=$c cargo test --release -p math-cuda --features test-faults --lib -- --exact \
    argue_fused::compiled::tests::compiled_walks_make_the_interpreters_sums --nocapture --test-threads=1 > $OUT/parity-$c.log 2>&1 || status=$?
  echo "card $c: $(grep -E 'compiled zerocheck parity|test result' $OUT/parity-$c.log | tr '\n' ' ')"
  [ $status -eq 0 ] || bad "parity on card $c exit $status"
  grep -q 'test result: ok. 1 passed' $OUT/parity-$c.log || bad "parity on card $c: not exactly one test passed"
  grep -Eq 'compiled zerocheck parity: [1-9][0-9]* cases' $OUT/parity-$c.log || bad "parity on card $c: no positive case count"
done

if [ $fail -eq 0 ]; then
  echo "VERDICT: two-card PASS"
else
  echo "VERDICT: two-card FAIL"
  exit 1
fi
