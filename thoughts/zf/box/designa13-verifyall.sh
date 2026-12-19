#!/bin/bash
# Design A13: verify every two-leaf proof of the named arm dirs (CPU only, cards idle). The fixed key is a
# function of the block's tuple and the cut share alone (prover-side A12 words do not enter it), so it is
# derived ONCE per (block, share) under keys/<share>/ and every arm's proof of that block is verified against it.
# Usage: designa12-verifyall.sh <cli> <PAR> "<dir>:<share>" ...
set -uo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root CUDA_VISIBLE_DEVICES=
CLI=$1 PAR=$2; shift 2
W=/root/zf/designA13; ELF=$W/in/ethrex_gp2.elf
export RAYON_NUM_THREADS=$((120 / PAR))
TLB0="ZF_A7_TWOLEAF=1 ZF_A6_L3TAIL=1 ZF_A10_XSTORE=1 ZF_A10_VALIDATE=beside ZF_A10_LAZYCUT=1"
# 1. keys
declare -A seen
n=0
for spec in "$@"; do
  d=${spec%%:*} pct=${spec##*:}; mkdir -p $W/keys/$pct
  for p in $d/proofs/*.proof; do
    b=${p##*input_}; b=${b%.proof}; k=$W/keys/$pct/$b.r2fk
    { [ -s $k ] || [ -n "${seen[$pct/$b]:-}" ]; } && continue
    seen[$pct/$b]=1
    ( env $TLB0 ZF_A7_LEFT_PCT=$pct $CLI fixed-key $ELF --proof $p --compression 4 --block $b -o $k.tmp > $W/keys/$pct/$b.key.log 2>&1 && mv $k.tmp $k || echo "KEY $pct $b FAIL | $(tail -1 $W/keys/$pct/$b.key.log | cut -c1-120)" ) &
    n=$((n + 1)); [ $((n % PAR)) -eq 0 ] && wait
  done
done
wait
# 2. verifies
n=0
for spec in "$@"; do
  d=${spec%%:*} pct=${spec##*:}
  for p in $d/proofs/*.proof; do
    b=${p##*input_}; b=${b%.proof}; k=$W/keys/$pct/$b.r2fk
    ( env $TLB0 ZF_A7_LEFT_PCT=$pct $CLI verify $p $ELF --fixed-key $k --compression 4 > ${p%.proof}.verify.log 2>&1 && echo "VERIFY ${d#$W/} $b OK" ) || echo "VERIFY ${d#$W/} $b FAIL | $(tail -1 ${p%.proof}.verify.log | cut -c1-120)" &
    n=$((n + 1)); [ $((n % PAR)) -eq 0 ] && wait
  done
done
wait
echo "VERDICT: verifyall done $(date -u +%T)"
