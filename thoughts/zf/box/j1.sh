#!/usr/bin/env bash
# J-1 on card 0. j1.sh build | j1.sh run <control|all|small> <block> [forge]
# Env: EXPECT_HEAD (the sha the tree must be at), J1_ELF, J1_IN (a folder with input_<block>.bin).
set -euo pipefail
SELF=$(readlink -f "$0"); W=/root/zf/j1; SRC=$W/src; LG=$W/lg; mkdir -p "$LG" "$W/bin" "$W/out"
. "$W/env.sh"                       # PATH and CUDA_HOME of this box, written by hand at set-up
export CUDA_VISIBLE_DEVICES=0 CARGO_TARGET_DIR=$W/tgt CARGO_INCREMENTAL=0
[ "$(git -C "$SRC" rev-parse HEAD)" = "${EXPECT_HEAD:?}" ] || { echo "VERDICT: WRONG HEAD"; exit 8; }

idle() {
  local used apps uuid
  used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
  uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid" || true)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ] || { echo "VERDICT: CARD 0 BUSY ($used MiB, $apps apps)"; exit 9; }
}

case "$1" in
build)
  # The covered forms' zerocheck programs, exported by a first build, then compiled into the second:
  # today's forms keep their walks, so neither arm falls back to the interpreter where level 1 does not.
  Z=$SRC/crypto/math-cuda/zc_programs; X=$W/zc; rm -rf "$X"; mkdir -p "$X"
  cd "$SRC"; git checkout -q -- crypto/math-cuda/zc_programs
  cargo build --release --locked -p cli --bin cli --features cuda > "$LG/build-1.log" 2>&1 || { tail -30 "$LG/build-1.log"; echo "VERDICT: BUILD 1 FAILED"; exit 6; }
  LAMBDA_VM_J1_EXPORT=$X "$CARGO_TARGET_DIR/release/cli" prove "$J1_ELF" --input "$J1_IN/input_25475471.bin" -o "$W/out/none.proof" --compression 4 > "$LG/export.log" 2>&1 || true
  [ "$(grep -c '^J1 SELECT' "$LG/export.log")" -eq 4 ] || { tail -20 "$LG/export.log"; echo "VERDICT: EXPORT FAILED"; exit 6; }
  cp "$X"/* "$Z/"; grep '^J1 SELECT' "$LG/export.log" | sed 's/^J1 SELECT //' >> "$Z/SELECT"
  touch crypto/math-cuda/build.rs
  cargo build --release --locked -p cli --bin cli --features cuda > "$LG/build-2.log" 2>&1 || { tail -30 "$LG/build-2.log"; echo "VERDICT: BUILD 2 FAILED"; exit 6; }
  cp "$CARGO_TARGET_DIR/release/cli" "$W/bin/cli-j1"
  bash "$SELF" package; tail -4 "$Z/SELECT"; echo "VERDICT: BUILT"
  ;;
again)
  # A change of the harness alone: the programs of the last `build` stay in the tree.
  cd "$SRC"; [ "$(grep -c scratch crypto/math-cuda/zc_programs/SELECT)" -eq 4 ] || { echo "VERDICT: NO PROGRAMS"; exit 6; }
  cargo build --release --locked -p cli --bin cli --features cuda > "$LG/build-3.log" 2>&1 || { tail -30 "$LG/build-3.log"; echo "VERDICT: BUILD 3 FAILED"; exit 6; }
  cp "$CARGO_TARGET_DIR/release/cli" "$W/bin/cli-j1.new" && mv "$W/bin/cli-j1.new" "$W/bin/cli-j1"
  bash "$SELF" package; echo "VERDICT: BUILT"
  ;;
package)
  rm -rf "$W/pkg"; mkdir -p "$W/pkg"
  ( cd "$W/pkg"; "$W/bin/cli-j1" vm-key -o k.key && "$W/bin/cli-j1" program-key k.key "$J1_ELF" --ethrex -o c4.pkg ) > "$LG/package.log" 2>&1 || { tail -5 "$LG/package.log"; echo "VERDICT: PACKAGE FAILED"; exit 6; }
  ;;
run)
  mode=$2; b=$3; tag=$mode-$b-$(date -u +%H%M%S)
  idle
  echo "BEFORE $(date -u +%T) load $(cut -d' ' -f1-3 /proc/loadavg) free $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GB · others over 2 % of a core:"
  top -b -n 2 -d 1 -w 200 | awk '/^top/{n++} n==2 && $1 ~ /^[0-9]+$/ && $9 > 2 {print "  " $1, $9 "%", $12, $13}' | grep -v ' top$' | head -12 || true
  rm -f "$W/out/$b.proof"
  LAMBDA_VM_J1=$mode LAMBDA_VM_J1_CUT=$W/cut/cut_$b.bin LAMBDA_VM_J1_FORGE=${4:-} "$W/bin/cli-j1" prove-program "$W/pkg/c4.pkg" --input "$J1_IN/input_$b.bin" -o "$W/out/$b.proof" --time > "$LG/$tag.log" 2>&1 &
  # Its host memory, twice a second; over the limit this run (and nothing else) stops.
  pid=$!; peak=0; over=
  while s=$(grep -s '^Vm[HR]' "/proc/$pid/status") && [ -n "$s" ]; do
    peak=$(awk '/VmHWM/{print int($2/1048576*10)/10}' <<< "$s"); now=$(awk '/VmRSS/{print int($2/1048576)}' <<< "$s")
    [ "$now" -lt "${J1_MAX_GB:-55}" ] || { over=" · STOPPED, over ${J1_MAX_GB:-55} GB of host memory"; kill "$pid"; break; }
    sleep 0.5
  done
  wait "$pid" && rc=0 || rc=$?
  grep -a "^G0 LEVEL 1\|^G2 PROVE prep Digested\|^J1 " "$LG/$tag.log" | cut -c1-420 || true
  own=$(grep -ao "^G0 LEVEL 1: .* prove [0-9.]*" "$LG/$tag.log" | grep -o "[0-9.]*$" || echo none)
  echo "VERDICT: rc $rc block $b own level 1 $own s · host memory $peak GB$over · log $LG/$tag.log"
  exit "$rc"
  ;;
esac
