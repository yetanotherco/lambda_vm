#!/bin/bash
# Design A11: key + verify a run's two-leaf proofs, PAR at a time (CPU only). Usage: designa11-verify.sh <cli> <dir> "<env words>" [PAR]
set -uo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root CUDA_VISIBLE_DEVICES=
CLI=$1 D=$2 EV=$3 PAR=${4:-4}
ELF=/root/zf/designA11/in/ethrex_gp2.elf
export RAYON_NUM_THREADS=$((120 / PAR))
one() {
  local p=$1 b=${1##*input_}; b=${b%.proof}; local k=${p%.proof}.r2fk
  ( eval env $EV $CLI fixed-key $ELF --proof $p --compression 4 --block $b -o $k > ${p%.proof}.key.log 2>&1 && \
    eval env $EV $CLI verify $p $ELF --fixed-key $k --compression 4 > ${p%.proof}.verify.log 2>&1 && echo "VERIFY $D $b OK" ) || echo "VERIFY $D $b FAIL | $(tail -1 ${p%.proof}.key.log | cut -c1-120) | $(tail -1 ${p%.proof}.verify.log 2>/dev/null | cut -c1-120)"
}
n=0
for p in $D/proofs/*.proof; do
  one $p & n=$((n + 1))
  [ $((n % PAR)) -eq 0 ] && wait
done
wait
