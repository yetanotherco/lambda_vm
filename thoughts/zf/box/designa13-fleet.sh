#!/bin/bash
# Design A13 fleet on Box B: 13 first-visit blocks (3 named + 10 fresh-2026-12-18), ordinary in the same run, one
# process pair per arm; then every proof verified (CPU, cards idle): ordinary by `verify`, two-leaf arms against the
# fixed key of their (block, cut share), derived once per pair under keys/<share>/ (keys/72 is A12's, so an A13 proof
# is checked against a key no A13 code made).
# Env: EXPECT_HEAD, TAG, ARMS, ARMENV_<arm> (extra words), ARMCLI_<arm> (cli path), ARMPCT_<arm> (share, default 66).
set -uo pipefail
W=/root/zf/designA13
export VERIFY=0 RAYON=${RAYON:-120}
export BLOCKS="${BLOCKS:-25475471 25481021 26427147 26654460 26654791 26655127 26655454 26655782 26656114 26656211 26656376 26656703 26657030}"
for a in $ARMS; do p=ARMPCT_$a; [ -n "${!p:-}" ] && export ARMENV_$a="$(v=ARMENV_$a; echo "${!v:-} ZF_A7_LEFT_PCT=${!p}")"; done
bash $W/wt/thoughts/zf/box/designa13-run.sh || { echo "VERDICT: run failed"; exit 1; }
O=$W/$TAG; CLI=$W/cli-${EXPECT_HEAD:0:9}; ELF=$W/in/ethrex_gp2.elf
NB=$(echo $BLOCKS | wc -w)
echo "== sums"
for a in $ARMS; do
  echo "$a: $(grep -a -o "^BLOCK SERIES [0-9]*/$NB: [^ ]* · levels [0-9.]*" $O/$a/coord.log | awk '{s+=$NF; n++} END{printf "%.2f over %d", s, n}') | coord peak max $(grep -a -o 'peak [0-9.]* GiB' $O/$a/coord.log | awk '{if ($2>m) m=$2} END{print m}') GiB"
done
( export CUDA_VISIBLE_DEVICES= RAYON_NUM_THREADS=12
  for a in $ARMS; do case $a in ordinary*) ;; *) continue;; esac
    n=0; for p in $O/$a/proofs/*.proof; do
      b=${p##*input_}; b=${b%.proof}
      ( $CLI verify $p $ELF --compression 4 > ${p%.proof}.verify.log 2>&1 && echo "VERIFY $a $b OK" ) || echo "VERIFY $a $b FAIL" &
      n=$((n+1)); [ $((n % 10)) -eq 0 ] && wait
    done; wait
  done )
specs=()
for a in $ARMS; do case $a in ordinary*) continue;; esac; p=ARMPCT_$a; specs+=("$O/$a:${!p:-66}"); done
[ ${#specs[@]} -gt 0 ] && bash $W/wt/thoughts/zf/box/designa13-verifyall.sh $CLI 12 "${specs[@]}"
echo "VERDICT: designA13 fleet $TAG done $(date -u +%T)"
