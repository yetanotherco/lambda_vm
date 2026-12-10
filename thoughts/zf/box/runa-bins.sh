#!/bin/bash
# Run A (D-VERIFIER-POC-PICK-fable): default argue bins (cap 2^26) vs one table a bin (cap 2^0).
# Arm A = 144516a69 (origin/main + measurement prints), arm B = 4c4fbd21f (+ BlockFormat::DEFAULT bin cap 0).
# n21, one card. Usage: bash runa-bins.sh   (from /root/zf/runa-bins/wt)
set -euo pipefail
EXPECT_HEAD=4c4fbd21f
A_SHA=144516a69
export CUDA_HOME=/usr/local/cuda PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
OUT=/root/zf/runa-bins/run; mkdir -p $OUT
say() { echo "RUNA $(date -u +%FT%TZ) $*" | tee -a $OUT/summary.log; }
head=$(git rev-parse --short=9 HEAD)
[ "$head" = "$EXPECT_HEAD" ] || { echo "VERDICT: RUNA HEAD MISMATCH $head"; exit 1; }
gpu_idle() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 500 ] && [ "$apps" -eq 0 ]
}
build() { # sha name
  git checkout -q --detach $1
  nice -n 5 cargo build --release -p cli --features cuda -j 24 > $OUT/build.$2.log 2>&1 || { tail -30 $OUT/build.$2.log; echo "VERDICT: RUNA BUILD $2 FAILED"; exit 1; }
  if grep -aq 'empty cubin stubs' $OUT/build.$2.log; then echo "VERDICT: RUNA STUB CUBINS"; exit 1; fi
  cp target/release/cli $OUT/cli.$2
}
[ -x $OUT/cli.B ] || build $EXPECT_HEAD B
[ -x $OUT/cli.A ] || build $A_SHA A
git checkout -q --detach $EXPECT_HEAD
IN=/root/zf/bench/gp2in; E=/root/zf/poca/ethrex_gp2.elf
sha256sum $OUT/cli.A $OUT/cli.B $E | sed 's/^/SHA /' | tee -a $OUT/summary.log
exec 8>/root/zf/n21-timing.lock
flock -w 1800 8 || { echo "VERDICT: RUNA LOCK TIMEOUT"; exit 9; }
for rep in 1 2; do
  for b in 25475471 25481021 26427147; do
    if [ $rep = 1 ]; then arms="A B"; else arms="B A"; fi
    for arm in $arms; do
      for i in $(seq 1 40); do gpu_idle && break; sleep 15; done
      gpu_idle || { say "GPU busy before $b $arm"; echo "VERDICT: RUNA GPU BUSY"; exit 9; }
      L=$OUT/$b.$arm.$rep
      rc=0; $OUT/cli.$arm prove $E --input $IN/$b.ssz -o $L.proof --time > $L.log 2>&1 || rc=$?
      vrc=0; $OUT/cli.$arm verify $L.proof $E --time > $L.verify.log 2>&1 || vrc=$?
      raw=$(sed -nE 's/^Proving time: ([0-9.]+)s.*/\1/p' $L.log | tail -1)
      ph=$(grep -h '^BLOCK PHASES:' $L.log | tail -1 | sed -E 's/.* A ([0-9.]+) · B ([0-9.]+).*/A=\1 B=\2/')
      l1=$(grep -h '^BLOCK LEVEL 1:' $L.log | sed -E 's/.*prove ([0-9.]+) · end ([0-9.]+)/L1prove=\1 L1end=\2/')
      rows=$(grep -h 'ROWS:' $L.log | sed -E 's/BLOCK LEVEL ([0-9]+) ROWS: ([0-9]+) instrs/L\1rows=\2/' | tr '\n' ' ')
      bb=$(grep -h '^BLOCK BASE BYTES' $L.log | sed -E 's/BLOCK BASE BYTES: ([0-9]+) .*/\1/')
      fb=$(grep -h 'Block proof written' $L.log | sed -E 's/.*\(([0-9]+) bytes\).*/\1/')
      ver=$(grep -hE 'Verification succeeded|Verification time|rror' $L.verify.log | tr '\n' ' ' | cut -c1-120)
      say "ROW $b $arm rep$rep rc=$rc vrc=$vrc total=$raw $ph $l1 $rows base_bytes=$bb file_bytes=$fb verify='$ver'"
    done
  done
done
grep -h 'argue' $OUT/*.A.1.log | grep 'BASE BYTES' | head -1 | sed 's/^/ARM A /' | tee -a $OUT/summary.log
grep -h 'argue' $OUT/*.B.1.log | grep 'BASE BYTES' | head -1 | sed 's/^/ARM B /' | tee -a $OUT/summary.log
echo "VERDICT: RUNA DONE (read the ROW lines)" | tee -a $OUT/summary.log
