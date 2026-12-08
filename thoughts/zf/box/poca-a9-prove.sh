#!/bin/bash
# PoC A, A9: proofs with the slot layout on and off in one binary (n21, card).
set -uo pipefail
cd /workspace/wt/lambda_vm-pocA
CLI=target/release/cli
E=/root/zf/poca/ethrex_gp2.elf
IN=/root/zf/bench/gp2in
O=/root/zf/poca/a9; mkdir -p $O
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "VERDICT: GPU BUSY ($used MiB, $apps apps)"; exit 9; fi
echo "start $(date -u +%FT%TZ) $(git rev-parse --short HEAD 2>/dev/null)"
for b in ${BLOCKS:-25475471 25481021 26427147}; do
  for r in 1 2; do
    for L in 0 1; do
      POCA_LAYOUT=$L $CLI prove $E --input $IN/$b.ssz -o $O/$b-L$L-r$r.proof --compression ${COMP:-1} --time > $O/$b-L$L-r$r.log 2>&1
      rc=$?
      t=$(grep -iE "proving time|prove.*time" $O/$b-L$L-r$r.log | tail -1)
      bytes=$(stat -c %s $O/$b-L$L-r$r.proof 2>/dev/null || echo NA)
      echo "$b L=$L r=$r rc=$rc bytes=$bytes :: $t"
    done
  done
done
echo "VERDICT: done $(date -u +%FT%TZ)"
