#!/bin/bash
# Design A15 steady-state A/B on Box B (lead's method 12-19): every arm's process first proves the 3 training blocks
# (26654460 26655127 26656114: the K/C store's), then the 3 named blocks (25475471 25481021 26427147) are measured
# (MEASURED = blocks 4-6). Every proof verified after (CPU). Usage:
#   EXPECT_HEAD=<sha> TAG=<tag> ARMS="ordinary a ga ordinary2 b gb" ARMENV_ga="ZF_A15_GRID=2" GRID_ga=2 bash designa15-steady.sh
set -euo pipefail
W=/root/zf/designA15; cd $W
export TAG=${TAG:?} BLOCKS="26654460 26655127 26656114 25475471 25481021 26427147" RAYON=${RAYON:-120} VERIFY=0
echo START $(date -u +%T)
bash $W/wt/thoughts/zf/box/designa15-run.sh
rm -f /root/zf/BUSY-designA15
for a in $ARMS; do echo "MEASURED $a $(grep -a -o "^BLOCK SERIES [4-6]/6: [^ ]* · levels [0-9.]*" $TAG/$a/coord.log | awk "{s+=\$NF; printf \"%s \", \$NF} END{printf \"| %.2f\", s}")"; done
CLI=$W/cli-${EXPECT_HEAD:0:9}
specs=()
for a in $ARMS; do
  if [ "${a#ordinary}" != "$a" ]; then
    for p in $TAG/$a/proofs/*.proof; do ( CUDA_VISIBLE_DEVICES= RAYON_NUM_THREADS=20 $CLI verify $p /root/zf/designA13/in/ethrex_gp2.elf --compression 4 > ${p%.proof}.verify.log 2>&1 && echo VERIFY $p OK || echo VERIFY $p FAIL ) & done
  else
    g=GRID_$a; specs+=("$W/$TAG/$a:66:${!g:-12}")
  fi
done
wait
bash $W/wt/thoughts/zf/box/designa15-verifyall.sh $CLI 6 "${specs[@]}"
echo "VERDICT: $TAG done $(date -u +%T)"
