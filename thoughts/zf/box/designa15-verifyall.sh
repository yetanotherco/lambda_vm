#!/bin/bash
# Design A15 (from designa13-verifyall.sh): verify every two-leaf proof of the named arm dirs (CPU only, cards idle).
# The fixed key is a function of the block's tuple and the cut share; the tuple follows the base cut, so a grid
# arm (ZF_A15_GRID) gets its own key dir keys/<share>-g<grid> (grid 12 = the default).
# Usage: designa15-verifyall.sh <cli> <PAR> "<dir>:<share>:<grid>" ...
set -uo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root CUDA_VISIBLE_DEVICES=
CLI=$1 PAR=$2; shift 2
W=/root/zf/designA15; ELF=/root/zf/designA13/in/ethrex_gp2.elf
export RAYON_NUM_THREADS=$((120 / PAR))
TLB0="ZF_A7_TWOLEAF=1 ZF_A6_L3TAIL=1 ZF_A10_XSTORE=1 ZF_A10_VALIDATE=beside ZF_A10_LAZYCUT=1"
declare -A seen
n=0
for spec in "$@"; do
  IFS=: read -r d pct grid <<< "$spec"; kd=$W/keys/$pct-g$grid; mkdir -p $kd
  for p in $d/proofs/*.proof; do
    b=${p##*input_}; b=${b%.proof}; k=$kd/$b.r2fk
    { [ -s $k ] || [ -n "${seen[$kd/$b]:-}" ]; } && continue
    seen[$kd/$b]=1
    ( env $TLB0 ZF_A7_LEFT_PCT=$pct ZF_A15_GRID=$grid $CLI fixed-key $ELF --proof $p --compression 4 --block $b -o $k.tmp > $kd/$b.key.log 2>&1 && mv $k.tmp $k || echo "KEY $pct-g$grid $b FAIL | $(tail -1 $kd/$b.key.log | cut -c1-120)" ) &
    n=$((n + 1)); [ $((n % PAR)) -eq 0 ] && wait
  done
done
wait
n=0
for spec in "$@"; do
  IFS=: read -r d pct grid <<< "$spec"; kd=$W/keys/$pct-g$grid
  for p in $d/proofs/*.proof; do
    b=${p##*input_}; b=${b%.proof}; k=$kd/$b.r2fk
    ( env $TLB0 ZF_A7_LEFT_PCT=$pct ZF_A15_GRID=$grid $CLI verify $p $ELF --fixed-key $k --compression 4 > ${p%.proof}.verify.log 2>&1 && echo "VERIFY ${d#$W/} $b OK" ) || echo "VERIFY ${d#$W/} $b FAIL | $(tail -1 ${p%.proof}.verify.log | cut -c1-120)" &
    n=$((n + 1)); [ $((n % PAR)) -eq 0 ] && wait
  done
done
wait
echo "VERDICT: verifyall done $(date -u +%T)"
