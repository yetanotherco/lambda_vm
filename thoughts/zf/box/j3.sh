#!/usr/bin/env bash
# J-3 on one card, from the root of a clean checkout of zf/exp-j3-jump.
#   EXPECT_HEAD=<sha> [CARD=0] bash thoughts/zf/box/j3.sh
# Builds once (with the experiment's extension-ALU walk compiled, as today's is), proves and verifies the
# honest runs and the wrong traces on the card, then times 2^22 rows, without and with the pointer slot,
# against today's rows, 2 jobs. The stop line of 1.25 is read on the form without the slot.
# PATH and CUDA_HOME come from the caller or from /root/zf/j3/env.sh.
set -euo pipefail
W=/root/zf/j3; LG=$W/lg; mkdir -p "$LG"
if [ -f "$W/env.sh" ]; then . "$W/env.sh"; else export PATH=/root/.cargo/bin:$PATH CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; fi
CARD=${CARD:-0}; export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$W/tgt} CARGO_INCREMENTAL=0
head=$(git rev-parse HEAD)
[ "$head" = "${EXPECT_HEAD:?}" ] || { echo "VERDICT: WRONG HEAD $head"; exit 8; }

idle() {
  local used uuid apps
  used=$(nvidia-smi -i "$CARD" --query-gpu=memory.used --format=csv,noheader,nounits)
  uuid=$(nvidia-smi -i "$CARD" --query-gpu=uuid --format=csv,noheader)
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid" || true)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ] || { echo "VERDICT: CARD $CARD BUSY ($used MiB, $apps apps)"; exit 9; }
}

# The walks, without and with the pointer slot: exported by `export_the_compiled_walk`, copied into this tree only, never committed there. One
# printed line a session says which programs run compiled (today's extension ALU: ad6cc8accf10244e).
Z=crypto/math-cuda/zc_programs; C=crypto/math-cuda/src/argue_fused/compiled.rs
git checkout -q -- "$Z" "$C"
cp thoughts/zf/box/j3-zc/*.zc thoughts/zf/box/j3-zc/*.split "$Z/"
cat thoughts/zf/box/j3-zc/SELECT >> "$Z/SELECT"
key=$(cut -d' ' -f1 thoughts/zf/box/j3-zc/SELECT | tr '\n' ' ')
python3 - "$C" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = "        let index = find(programs(), live, k)?;\n"
assert s.count(old) == 1, "the lookup moved"
s = s.replace(old, "        let found = find(programs(), live, k);\n        eprintln!(\"J3 WALK {k:016x} compiled {}\", found.is_some());\n        let index = found?;\n")
open(p, "w").write(s)
PY
trap 'git checkout -q -- "$Z" "$C"; git clean -fdq -- "$Z"' EXIT   # both are restored however this ends
touch crypto/math-cuda/build.rs
cargo test --release --locked -p lambda-vm-prover --features cuda --lib --no-run > "$LG/build.log" 2>&1 || { tail -30 "$LG/build.log"; echo "VERDICT: BUILD FAILED"; exit 6; }
BIN=$(grep -ao "$CARGO_TARGET_DIR/release/deps/lambda_vm_prover-[0-9a-f]*" "$LG/build.log" | tail -1)
[ -x "$BIN" ] || BIN=$(ls -t "$CARGO_TARGET_DIR"/release/deps/lambda_vm_prover-* | grep -v '\.' | head -1)
export CUDA_VISIBLE_DEVICES=$CARD
nvidia-smi -i "$CARD" --query-gpu=name,power.limit,driver_version --format=csv,noheader

mkdir -p "$W/zc"
now=$(J3_ZC=$W/zc "$BIN" --exact lfm::jm::tests::export_the_compiled_walk --ignored --nocapture 2>/dev/null | grep -a -o "J3 SELECT [0-9a-f]*" | cut -d' ' -f3 | tr '\n' ' ')
[ "$now" = "$key" ] || { echo "VERDICT: THE WALKS ARE STALE ($now, not $key)"; exit 6; }

free=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$free" -ge "${NEED_GIB:=24}" ] || { echo "VERDICT: $free GiB OF HOST MEMORY FREE, NOT $NEED_GIB"; exit 9; }
idle
"$BIN" lfm::jm:: --nocapture --test-threads=1 > "$LG/small.log" 2>&1 && small=ok || small=FAILED
"$BIN" --exact lfm::jm::tests::every_wrong_trace_is_refused_on_the_card --ignored --nocapture > "$LG/forge.log" 2>&1 && forge=ok || forge=FAILED
grep -a "^J3 FORGER" "$LG/forge.log" | cut -c1-200 || true
echo "small $small, wrong traces at 2^18 $forge"
grep -aq "ACCEPTED:\|| Accepted$" "$LG/forge.log" && { echo "VERDICT: A WRONG TRACE WAS ACCEPTED (see $LG/forge.log)"; exit 5; }
[ "$small$forge" = okok ] || { echo "VERDICT: FUNCTIONAL FAILED (see $LG)"; exit 5; }

# Sizes fixed before any number: the brief's (2^22 extension-ALU rows, N = M = 48770), and N = M = 43688, where
# the base ALU, copy and control tables are full at 2^17. The verdict is read on the first; the second is a
# diagnosis of the padding.
once() { # once <log> <test> <full> <rounds>
  idle
  J3_LOG=22 J3_FULL=$3 J3_ROUNDS=$4 "$BIN" --exact "lfm::jm::tests::$2" --ignored --nocapture > "$LG/$1.log" 2>&1 || { tail -5 "$LG/$1.log"; echo "VERDICT: $1 FAILED"; exit 7; }
}
for job in 1 2; do
  for full in 0 1; do
    once "time-$full-$job" timing_against_plain "$full" 3
    [ "$job" = 1 ] && grep -a "^J3 ROWS" "$LG/time-$full-$job.log"
    [ "$job$full" = 10 ] && { grep -a "^J3 WALK" "$LG/time-0-1.log" | sort | uniq -c; }
    grep -a "^J3 TIME\|^J3 MEDIAN" "$LG/time-$full-$job.log"
  done
done
for full in 0 1; do
  once "share-$full" where_the_extra_time_goes "$full" 5
  grep -a "^J3 SHARE" "$LG/share-$full.log"
done
for job in 1 2; do
  once "row-$job" what_a_row_costs 0 3
  grep -a "^J3 ROW " "$LG/row-$job.log"
done
med=$(grep -ah '^J3 MEDIAN.*total' "$LG"/time-0-?.log | sed 's/^J3 MEDIAN N=M=[0-9]* total: //' | paste -sd'|' -)
echo "VERDICT: DONE · the brief's size, total: $med · pre-registered for J 1.12 to 1.20 of plain, stop over 1.25"
